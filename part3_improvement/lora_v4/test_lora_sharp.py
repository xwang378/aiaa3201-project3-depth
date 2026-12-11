"""Fold-0 Smoke Benchmark for Boundary-Preserving Geometric LoRA (V4).

Key scientific finding from L0 (adapt_conv=True, w_grad_gt=0.15):
  - AbsRel plummeted 0.09508 -> 0.09143 (-0.00365!) and RMSE 0.3985 -> 0.3788m (-19.7mm!),
  - BUT adapting high-res upsampling convs against blurry Kinect-inpainted NYU GT dropped BF1 0.36 -> 0.26!

This benchmark directly validates our two boundary-preserving fixes on Fold 0 (159 unseen scenes):
  1. Freeze high-res upsampling convs (adapt_conv=False): inject LoRA ONLY into geometric/camera/transformer
     Linear layers (input_adapter, camera_token_adapter, camera_layer, prompt_camera[0..3], to_latents, depth_mlp)
     and optionally last-4 ViT blocks[8..11].
  2. Replace blurry Kinect GT gradient loss with scale-invariant Synthetic-Edge Self-Distillation:
     ||grad(log D_pred) - grad(log D_raw)||_1, preserving UniDepthV2's synthetic-trained crispness!
"""
import os
from pathlib import Path
import json
import sys
import time

import h5py
import numpy as np
from scipy.io import loadmat
import torch
import torch.nn.functional as F

ROOT = Path.cwd()
HERE = Path(__file__).resolve().parent
P3_ROOT = HERE.parent
for p in (
    ROOT / "third_party/UniDepth",
    HERE,
    P3_ROOT / "edge_aware_v2",
    P3_ROOT / "stage1_upgrade_v3",
    ROOT / "edge_aware_v2",
    ROOT / "stage1_upgrade_v3",
    ROOT / "part3_improvement/results/edge_aware_v2/scripts",
):
    if p.exists() and str(p) not in sys.path:
        sys.path.insert(0, str(p))

from unidepth.models import UniDepthV2
import lora_unidepth as lu
import edge_refinement as er_metrics
import fast_edge_refinement as fast

DATA = Path(os.environ.get("PROJECT3_DATA_DIR", "/data/disk1/shared/aiaa3201/project3_depth"))
WEIGHTS = Path(os.environ.get("PROJECT3_WEIGHTS_DIR", "/data/disk1/shared/aiaa3201/checkpoints/unidepth_v2_vits14"))
FOLDS_PATH = ROOT / "part3_improvement/results/scene_cv_5fold/folds.json"
OUT = Path(os.environ.get("PROJECT3_OUT_DIR", str(ROOT / "part3_improvement/results/lora_v4/smoke")))


def make_valid_mask(gt: np.ndarray) -> np.ndarray:
    m = np.zeros((480, 640), dtype=bool)
    m[45:471, 41:601] = True
    m &= np.isfinite(gt) & (gt > 0.001) & (gt < 10.0)
    return m


def compute_sharp_loss(pred: torch.Tensor, gt: torch.Tensor, raw_d: torch.Tensor, mask: torch.Tensor,
                       w_rmse: float = 0.05, w_edge_distill: float = 0.0):
    pred_c = pred.float().clamp(0.001, 10.0)
    gt_f = gt.float()
    m_f = mask.float()
    cnt = m_f.sum(dim=(1, 2, 3)).clamp_min(1.0)
    loss = ((((pred_c - gt_f).abs() / gt_f.clamp_min(1e-3)) * m_f).sum(dim=(1, 2, 3)) / cnt).mean()
    if w_rmse > 0:
        loss = loss + w_rmse * torch.sqrt((((pred_c - gt_f) ** 2) * m_f).sum(dim=(1, 2, 3)) / cnt + 1e-8).mean()
    if w_edge_distill > 0:
        # Scale-invariant synthetic-edge self-distillation against frozen pretrained D_raw!
        loss = loss + w_edge_distill * lu.multiscale_log_grad_loss(pred_c, raw_d.float().clamp(0.001, 10.0), mask)
    return loss


def eval_fold0(model, rgbs, gts, held0, spec, device):
    model.eval()
    s2_p = {
        "res_r": 8, "eps_d": 2e-3, "eps_rgb": 5e-3, "rgb_weight": 0.5,
        "snap_r": 5, "sigma_c": 0.08, "sigma_s": 5.0, "mode": "weighted_median",
        "gate_r": 3, "tau_lo": 0.12, "tau_hi": 0.26,
        "slope_lo": 0.03, "slope_hi": 0.07, "rgb_lo": 0.04, "rgb_hi": 0.12,
        "max_shift": 0.25, "sigma_g": 0.05, "strength": 0.70,
    }
    rows, rows_s2 = [], []
    with torch.inference_mode():
        for pos in held0:
            rgb, gt = rgbs[pos], gts[pos]
            x = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).to(device)
            with torch.autocast("cuda", dtype=torch.float16):
                pred_t, _ = lu.forward_full_diff(model, x, spec)
            pred_np = pred_t.float().squeeze().cpu().numpy()
            assert np.isfinite(pred_np).all() and (pred_np > 0).all()
            ctx = er_metrics.GTContext(gt, rgb)
            rows.append(ctx.evaluate(pred_np.astype(np.float32)))

            rgb_f32 = x.float() / 255.0
            log_d = pred_t.float().clamp_min(1e-6).log()
            zero_r = torch.zeros((1, 1, 35, 46), device=device, dtype=torch.float32)
            d_s2, _ = fast.apply_stage2_fast(log_d, zero_r, rgb_f32, s2_p, use_gate=True)
            rows_s2.append(ctx.evaluate(d_s2.squeeze().cpu().numpy().astype(np.float32)))
    def agg(rr):
        return {k: float(np.mean([r[k] for r in rr])) for k in ("absrel", "rmse_m", "delta1", "boundary_f1", "flying_pixel_ratio", "flat_tex_grad", "alpha_mae")}
    return agg(rows), agg(rows_s2)


def train_one(model, base_sd, f_orig, t_orig, f_flip, t_flip, raw_orig, raw_flip, rgbs, gt_t, mask_t, fit_idx, cfg, seed, device):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    lu.unwrap_and_reset(model, base_sd)
    info = lu.inject_lora(
        model, rank=cfg["rank"], alpha=cfg["alpha"], dropout=cfg["dropout"],
        encoder_last_k=cfg.get("encoder_last_k", 0),
        adapt_camera_layer=True, adapt_conv=cfg.get("adapt_conv", False),
    )
    spec = lu.get_nyu_preprocess_spec(model)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=cfg["wd"])
    epochs = cfg["epochs"]
    bs = cfg["batch_size"]
    steps_per_ep = int(np.ceil(len(fit_idx) / bs))
    total_steps = epochs * steps_per_ep
    warmup_steps = steps_per_ep
    def lr_lambda(step):
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + np.cos(np.pi * prog))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    rng = np.random.default_rng(seed)
    for m in model.modules():
        if isinstance(m, (lu.LoRALinear, lu.LoRAConv2d)):
            m.train()

    l0, l1 = None, None
    gnorms = []
    for ep in range(epochs):
        perm = rng.permutation(fit_idx)
        ep_l = []
        for batch in np.array_split(perm, steps_per_ep):
            flips = rng.random(len(batch)) < 0.5
            gb = torch.stack([torch.flip(gt_t[i], dims=[2]) if flp else gt_t[i] for i, flp in zip(batch, flips)], dim=0).to(device)
            mb = torch.stack([torch.flip(mask_t[i], dims=[2]) if flp else mask_t[i] for i, flp in zip(batch, flips)], dim=0).to(device)
            rb = torch.stack([raw_flip[i] if flp else raw_orig[i] for i, flp in zip(batch, flips)], dim=0).to(device)

            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                if cfg["mode"] == "dec":
                    fl = [torch.stack([f_flip[j][i] if flp else f_orig[j][i] for i, flp in zip(batch, flips)], dim=0) for j in range(4)]
                    tl = [torch.stack([t_flip[j][i] if flp else t_orig[j][i] for i, flp in zip(batch, flips)], dim=0) for j in range(4)]
                    pred, _ = lu.forward_decoder_from_cached(model, fl, tl, spec)
                else:
                    xb_l = []
                    for i, flp in zip(batch, flips):
                        x = torch.from_numpy(rgbs[i]).permute(2, 0, 1)
                        if flp:
                            x = torch.flip(x, dims=[2])
                        if rng.random() < 0.5:
                            x = (x.float() * float(rng.uniform(0.92, 1.08)) + float(rng.uniform(-8.0, 8.0))).clamp(0.0, 255.0).to(torch.uint8)
                        xb_l.append(x)
                    xb = torch.stack(xb_l, dim=0).to(device)
                    pred, _ = lu.forward_full_diff(model, xb, spec)
                loss = compute_sharp_loss(pred, gb, rb, mb, w_rmse=cfg["w_rmse"], w_edge_distill=cfg["w_edge_distill"])
            assert torch.isfinite(loss), f"Non-finite loss ep={ep}"
            loss.backward()
            gn = float(torch.nn.utils.clip_grad_norm_(params, 2.0))
            assert np.isfinite(gn), f"Non-finite grad norm ep={ep}"
            gnorms.append(gn)
            opt.step()
            sched.step()
            ep_l.append(float(loss.item()))
        ml = float(np.mean(ep_l))
        if l0 is None: l0 = ml
        l1 = ml
    model.eval()
    return model, info, l0, l1, float(np.median(gnorms)), float(np.percentile(gnorms, 95))


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    model = UniDepthV2.from_pretrained(str(WEIGHTS), local_files_only=True).to(device).eval()
    base_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    spec = lu.get_nyu_preprocess_spec(model)

    ids = loadmat(DATA / "splits.mat")["trainNdxs"].reshape(-1).astype(int) - 1
    folds_obj = json.loads(FOLDS_PATH.read_text())
    fmap = {int(i): int(f["fold_id"]) for f in folds_obj["folds"] for i in f["held_out_nyu_indices_0based"]}
    scene_fold = np.array([fmap[int(i)] for i in ids], dtype=int)
    fit0, held0 = np.flatnonzero(scene_fold != 0), np.flatnonzero(scene_fold == 0)

    rgbs = np.empty((len(ids), 480, 640, 3), dtype=np.uint8)
    gts = np.empty((len(ids), 480, 640), dtype=np.float32)
    masks = np.empty((len(ids), 480, 640), dtype=bool)
    with h5py.File(DATA / "nyu_depth_v2_labeled.mat", "r") as mat_h5:
        for pos, idx in enumerate(ids):
            rgbs[pos] = mat_h5["images"][int(idx)].transpose(2, 1, 0)
            gts[pos] = mat_h5["depths"][int(idx)].T
            masks[pos] = make_valid_mask(gts[pos])
    gt_t = torch.from_numpy(gts)[:, None]
    mask_t = torch.from_numpy(masks)[:, None]

    # Pre-extract frozen ViT-S features + pretrained D_raw (orig + flip) for synthetic-edge self-distillation!
    print("Pre-extracting frozen ViT-S features + pretrained D_raw (orig + flip)...", flush=True)
    te = time.time()
    f_orig, t_orig = [None] * 4, [None] * 4
    f_flip, t_flip = [None] * 4, [None] * 4
    raw_orig = torch.empty((len(ids), 1, 480, 640), dtype=torch.float16)  # CPU ~488 MB
    raw_flip = torch.empty((len(ids), 1, 480, 640), dtype=torch.float16)  # CPU ~488 MB
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        for s0 in range(0, len(ids), 16):
            s1 = min(s0 + 16, len(ids))
            xb = torch.from_numpy(rgbs[s0:s1]).permute(0, 3, 1, 2).to(device)
            xf = torch.flip(xb, dims=[3])
            fo, to = lu.encode_frozen_features(model, xb, spec)
            ff, tf = lu.encode_frozen_features(model, xf, spec)
            do, _ = lu.forward_decoder_from_cached(model, fo, to, spec)
            df, _ = lu.forward_decoder_from_cached(model, ff, tf, spec)
            raw_orig[s0:s1] = do.half().cpu()
            raw_flip[s0:s1] = df.half().cpu()
            if f_orig[0] is None:
                for j in range(4):
                    f_orig[j] = torch.empty((len(ids), *fo[j].shape[1:]), device=device, dtype=torch.bfloat16)
                    t_orig[j] = torch.empty((len(ids), *to[j].shape[1:]), device=device, dtype=torch.bfloat16)
                    f_flip[j] = torch.empty((len(ids), *ff[j].shape[1:]), device=device, dtype=torch.bfloat16)
                    t_flip[j] = torch.empty((len(ids), *tf[j].shape[1:]), device=device, dtype=torch.bfloat16)
            for j in range(4):
                f_orig[j][s0:s1] = fo[j].bfloat16(); t_orig[j][s0:s1] = to[j].bfloat16()
                f_flip[j][s0:s1] = ff[j].bfloat16(); t_flip[j][s0:s1] = tf[j].bfloat16()
    print(f"Cached BF16 features + raw_d in {time.time()-te:.1f}s | GPU={torch.cuda.memory_allocated()/(1<<20):.0f} MiB", flush=True)

    cfgs = {
        "S0_geo_r8_nodist":  {"mode": "dec", "rank": 8, "alpha": 16.0, "dropout": 0.05, "lr": 1.5e-4, "wd": 0.02, "epochs": 12, "batch_size": 8, "w_rmse": 0.05, "w_edge_distill": 0.0,  "adapt_conv": False},
        "S1_geo_r8_dist15":  {"mode": "dec", "rank": 8, "alpha": 16.0, "dropout": 0.05, "lr": 1.5e-4, "wd": 0.02, "epochs": 12, "batch_size": 8, "w_rmse": 0.05, "w_edge_distill": 0.15, "adapt_conv": False},
        "S2_geo_r8_dist35":  {"mode": "dec", "rank": 8, "alpha": 16.0, "dropout": 0.05, "lr": 1.5e-4, "wd": 0.02, "epochs": 12, "batch_size": 8, "w_rmse": 0.05, "w_edge_distill": 0.35, "adapt_conv": False},
        "S3_conv_r8_dist35": {"mode": "dec", "rank": 8, "alpha": 16.0, "dropout": 0.05, "lr": 1.5e-4, "wd": 0.02, "epochs": 12, "batch_size": 8, "w_rmse": 0.05, "w_edge_distill": 0.35, "adapt_conv": True},
        "S4_enc4_geo_r8_d3": {"mode": "e2e", "rank": 8, "alpha": 16.0, "dropout": 0.05, "lr": 1.2e-4, "wd": 0.02, "epochs": 10, "batch_size": 8, "w_rmse": 0.05, "w_edge_distill": 0.35, "adapt_conv": False, "encoder_last_k": 4},
    }

    print("\n=== FOLD-0 BOUNDARY-PRESERVING LORA BENCHMARK (Ref V3 Fold-0: AR=0.09508, RM=0.3985, d1=91.93%, BF1~0.41) ===", flush=True)
    print(f"{'Candidate':18s} | {'Params':>7s} | {'Loss0->End':>13s} | {'gMed/95':>9s} | {'AbsRel':>8s} | {'RMSE':>7s} | {'d1%':>6s} | {'BF1':>6s} | {'FlyPix':>6s} | {'FlatT':>7s} | {'s':>5s}", flush=True)
    out = {}
    for name, cfg in cfgs.items():
        ts = time.time()
        model, info, l0, l1, gmed, gp95 = train_one(model, base_sd, f_orig, t_orig, f_flip, t_flip, raw_orig, raw_flip, rgbs, gt_t, mask_t, fit0, cfg, 20261211, device)
        lu.merge_lora_weights(model)
        m_raw, m_s2 = eval_fold0(model, rgbs, gts, held0, spec, device)
        dt = time.time() - ts
        print(f"{name:18s} | {info['trainable_params']:7,d} | {l0:.4f}->{l1:.4f} | {gmed:4.2f}/{gp95:4.2f} | {m_raw['absrel']:8.6f} | {m_raw['rmse_m']:7.4f} | {m_raw['delta1']*100:6.3f} | {m_raw['boundary_f1']:6.4f} | {m_raw['flying_pixel_ratio']:6.4f} | {m_raw['flat_tex_grad']:7.5f} | {dt:5.1f}", flush=True)
        print(f"  + Fast Stage 2   | {'(merge)':>7s} | {'':>13s} | {'':>9s} | {m_s2['absrel']:8.6f} | {m_s2['rmse_m']:7.4f} | {m_s2['delta1']*100:6.3f} | {m_s2['boundary_f1']:6.4f} | {m_s2['flying_pixel_ratio']:6.4f} | {m_s2['flat_tex_grad']:7.5f} |", flush=True)
        out[name] = {"params": info["trainable_params"], "loss0": l0, "loss_end": l1, "raw_merged": m_raw, "plus_stage2": m_s2, "sec": dt}
        torch.cuda.empty_cache()

    (OUT / "fold0_sharp_lora.json").write_text(json.dumps(out, indent=2))
    print(f"\nSHARP LORA FOLD-0 BENCHMARK COMPLETE in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
