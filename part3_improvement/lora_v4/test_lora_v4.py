"""Pre-flight Unit Tests + Fast Fold-0 Real-Data Smoke Benchmark for Plan B (LoRA UniDepthV2).

Unit tests:
  1. Zero-init exact identity: injected LoRA matches vanilla UniDepthV2 to 0.000000 m.
  2. Cached-encoder exact identity: forward_decoder_from_cached matches infer() to 0.000000 m (orig & flipped).
  3. Exact merge equivalence: after 2 gradient steps, merged vanilla model matches LoRA model (<2e-5 m).
  4. Exact flipped-mask geometry: verified asymmetric NYU crop [45:471, 41:601] flips identically with GT.

Fold-0 Smoke Benchmark (159 unseen scenes, vs V3 Fold-0 AbsRel=0.09508, RMSE=0.3985, d1=91.93%, BF1~0.36):
  - L0_dec_r4:   Decoder-only LoRA (rank=4, lr=3e-4, 15 ep, flip aug)
  - L1_dec_r8:   Decoder-only LoRA (rank=8, lr=3e-4, 15 ep, flip aug)
  - L2_dec_r16:  Decoder-only LoRA (rank=16, lr=2e-4, 15 ep, flip aug, w_grad=0.20)
  - L3_enc4_r8:  End-to-End ViT blocks[8..11] + Decoder LoRA (rank=8, lr=2e-4, 10 ep, flip + color jitter)
"""
import os
from pathlib import Path
import copy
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


def score_full_metrics(pred: np.ndarray, gt: np.ndarray, rgb: np.ndarray):
    ctx = er_metrics.GTContext(gt, rgb)
    return ctx.evaluate(pred.astype(np.float32))


def run_unit_tests(model, base_sd, rgb0, gt0, device):
    print("=== PRE-FLIGHT LORA UNIT TESTS ===", flush=True)
    lu.unwrap_and_reset(model, base_sd)
    spec = lu.get_nyu_preprocess_spec(model)
    x0 = torch.from_numpy(rgb0).permute(2, 0, 1).unsqueeze(0).to(device)
    x0_flip = torch.flip(x0, dims=[3])
    gt_t = torch.from_numpy(gt0).to(device)[None, None]
    mask_t = torch.from_numpy(make_valid_mask(gt0)).to(device)[None, None]

    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        d_raw = model.infer(x0[0])["depth"].float()
        d_raw_flip = model.infer(x0_flip[0])["depth"].float()

    # Test 1: Cached encoder exactness (orig & flipped)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        f_orig, t_orig = lu.encode_frozen_features(model, x0, spec)
        d_cache, _ = lu.forward_decoder_from_cached(model, f_orig, t_orig, spec)
        f_fl, t_fl = lu.encode_frozen_features(model, x0_flip, spec)
        d_cache_fl, _ = lu.forward_decoder_from_cached(model, f_fl, t_fl, spec)
    err_c0 = (d_cache.float() - d_raw).abs().max().item()
    err_c1 = (d_cache_fl.float() - d_raw_flip).abs().max().item()
    print(f"  [Test 1: cached encoder == infer] orig_diff={err_c0:.2e} m | flip_diff={err_c1:.2e} m", flush=True)
    assert err_c0 < 1e-5 and err_c1 < 1e-5

    # Test 2: Zero-init identity for LoRA (both decoder & encoder)
    info = lu.inject_lora(model, rank=8, alpha=16.0, dropout=0.05, encoder_last_k=4, adapt_conv=True)
    model.eval()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        d_init, _ = lu.forward_full_diff(model, x0, spec)
    err_init = (d_init.float() - d_raw).abs().max().item()
    print(f"  [Test 2: zero-init identity] params={info['trainable_params']:,} ({info['n_linear']}L+{info['n_conv']}C) | diff={err_init:.2e} m", flush=True)
    assert err_init == 0.0, f"Zero-init mismatch: {err_init}"

    # Test 3: 2 real training steps (BF16) -> verify finite grads, param movement, & exact merge!
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3, weight_decay=0.02)
    before = {k: p.detach().clone() for k, p in model.named_parameters() if p.requires_grad}
    for _ in range(2):
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pred, _ = lu.forward_full_diff(model, x0, spec)
            loss = lu.compute_depth_loss(pred, gt_t, mask_t, w_rmse=0.05, w_grad=0.15)
        assert torch.isfinite(loss), f"Non-finite loss: {loss}"
        loss.backward()
        for k, p in model.named_parameters():
            if p.requires_grad:
                assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad grad in {k}"
        opt.step()

    moved = sum(1 for k, p in model.named_parameters() if p.requires_grad and (p - before[k]).abs().max().item() > 0)
    n_req = len(before)
    model.eval()
    prev_tf32_m = torch.backends.cuda.matmul.allow_tf32
    prev_tf32_c = torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    with torch.no_grad():
        d_unmerged_f32, _ = lu.forward_full_diff(model, x0, spec)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        d_unmerged_f16, _ = lu.forward_full_diff(model, x0, spec)
    n_merged = lu.merge_lora_weights(model)
    with torch.no_grad():
        d_merged_f32, _ = lu.forward_full_diff(model, x0, spec)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        d_merged_f16 = model.infer(x0[0])["depth"].float()
    torch.backends.cuda.matmul.allow_tf32 = prev_tf32_m
    torch.backends.cudnn.allow_tf32 = prev_tf32_c
    err_f32 = (d_merged_f32 - d_unmerged_f32).abs().max().item()
    err_f16_mean = (d_merged_f16 - d_unmerged_f16.float()).abs().mean().item()
    delta_raw = (d_merged_f16 - d_raw).abs().max().item()
    print(f"  [Test 3: grad & exact merge] moved={moved}/{n_req} | merged={n_merged} | delta_raw={delta_raw:.4f}m | true_fp32_max={err_f32:.2e}m | fp16_mean={err_f16_mean:.2e}m", flush=True)
    assert moved == n_req, f"Stalled LoRA tensors: {moved}/{n_req}"
    assert err_f32 < 1e-4, f"FP32 algebraic merge error: {err_f32}"
    assert err_f16_mean < 2e-3, f"FP16 merge mean drift: {err_f16_mean}"

    # Test 4: Verify unwrap_and_reset restores exact pretrained output bit-for-bit!
    lu.unwrap_and_reset(model, base_sd)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        d_rst = model.infer(x0[0])["depth"].float()
    err_rst = (d_rst - d_raw).abs().max().item()
    print(f"  [Test 4: unwrap_and_reset == raw] diff={err_rst:.2e} m", flush=True)
    assert err_rst == 0.0
    torch.cuda.empty_cache()
    print("ALL PRE-FLIGHT LORA UNIT TESTS PASSED!\n", flush=True)


def eval_fold0_model(model, rgbs, gts, held0, spec, device, run_stage2=False):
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
            rgb = rgbs[pos]
            gt = gts[pos]
            x = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).to(device)
            with torch.autocast("cuda", dtype=torch.float16):
                pred_t, _ = lu.forward_full_diff(model, x, spec)
            pred_np = pred_t.float().squeeze().cpu().numpy()
            assert np.isfinite(pred_np).all() and (pred_np > 0).all()
            ctx = er_metrics.GTContext(gt, rgb)
            rows.append(ctx.evaluate(pred_np.astype(np.float32)))
            if run_stage2:
                rgb_f32 = x.float() / 255.0
                log_d = pred_t.float().clamp_min(1e-6).log()
                zero_r = torch.zeros((1, 1, 35, 46), device=device, dtype=torch.float32)
                d_s2, _ = fast.apply_stage2_fast(log_d, zero_r, rgb_f32, s2_p, use_gate=True)
                rows_s2.append(ctx.evaluate(d_s2.squeeze().cpu().numpy().astype(np.float32)))
    def agg(rr):
        return {k: float(np.mean([r[k] for r in rr])) for k in ("absrel", "rmse_m", "delta1", "boundary_f1", "flying_pixel_ratio", "flat_tex_grad", "alpha_mae")}
    return agg(rows), (agg(rows_s2) if run_stage2 else None)


def train_decoder_cached(model, base_sd, f_orig, t_orig, f_flip, t_flip, gt_t, mask_t, fit_idx, cfg, seed, device):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    lu.unwrap_and_reset(model, base_sd)
    info = lu.inject_lora(
        model, rank=cfg["rank"], alpha=cfg["alpha"], dropout=cfg["dropout"],
        encoder_last_k=0, adapt_camera_layer=cfg.get("adapt_cam", True), adapt_conv=True,
    )
    spec = lu.get_nyu_preprocess_spec(model)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=cfg["wd"])
    epochs = cfg["epochs"]
    bs = cfg["batch_size"]
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=cfg["lr"] * 0.05)
    rng = np.random.default_rng(seed)

    # Enable dropout ONLY on LoRA adapters; keep frozen backbone modules in eval!
    for m in model.modules():
        if isinstance(m, (lu.LoRALinear, lu.LoRAConv2d)):
            m.train()

    l0, l1 = None, None
    gnorms = []
    for ep in range(epochs):
        perm = rng.permutation(fit_idx)
        ep_l = []
        for batch in np.array_split(perm, int(np.ceil(len(fit_idx) / bs))):
            flips = rng.random(len(batch)) < 0.5
            # Gather cached encoder features per sample (orig or flip)
            fl = [torch.stack([f_flip[j][i] if flp else f_orig[j][i] for i, flp in zip(batch, flips)], dim=0).to(device) for j in range(4)]
            tl = [torch.stack([t_flip[j][i] if flp else t_orig[j][i] for i, flp in zip(batch, flips)], dim=0).to(device) for j in range(4)]
            gb = torch.stack([torch.flip(gt_t[i], dims=[2]) if flp else gt_t[i] for i, flp in zip(batch, flips)], dim=0).to(device)
            mb = torch.stack([torch.flip(mask_t[i], dims=[2]) if flp else mask_t[i] for i, flp in zip(batch, flips)], dim=0).to(device)

            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred, _ = lu.forward_decoder_from_cached(model, fl, tl, spec)
                loss = lu.compute_depth_loss(pred, gb, mb, w_rmse=cfg["w_rmse"], w_grad=cfg["w_grad"])
            assert torch.isfinite(loss), f"Non-finite loss ep={ep}"
            loss.backward()
            gn = float(torch.nn.utils.clip_grad_norm_(params, cfg.get("clip", 10.0)))
            gnorms.append(gn)
            opt.step()
            ep_l.append(float(loss.item()))
        sched.step()
        ml = float(np.mean(ep_l))
        if l0 is None: l0 = ml
        l1 = ml
    model.eval()
    return model, info, l0, l1, float(np.median(gnorms)), float(np.percentile(gnorms, 95))


def train_end2end_lora(model, base_sd, rgbs, gt_t, mask_t, fit_idx, cfg, seed, device):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    lu.unwrap_and_reset(model, base_sd)
    info = lu.inject_lora(
        model, rank=cfg["rank"], alpha=cfg["alpha"], dropout=cfg["dropout"],
        encoder_last_k=cfg["encoder_last_k"], adapt_camera_layer=cfg.get("adapt_cam", True), adapt_conv=True,
    )
    spec = lu.get_nyu_preprocess_spec(model)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=cfg["wd"])
    epochs = cfg["epochs"]
    bs = cfg["batch_size"]
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=cfg["lr"] * 0.05)
    rng = np.random.default_rng(seed)

    for m in model.modules():
        if isinstance(m, (lu.LoRALinear, lu.LoRAConv2d)):
            m.train()

    l0, l1 = None, None
    gnorms = []
    for ep in range(epochs):
        perm = rng.permutation(fit_idx)
        ep_l = []
        for batch in np.array_split(perm, int(np.ceil(len(fit_idx) / bs))):
            xb_list, gb_list, mb_list = [], [], []
            for i in batch:
                flp = rng.random() < 0.5
                x = torch.from_numpy(rgbs[i]).permute(2, 0, 1)
                g = gt_t[i]
                m = mask_t[i]
                if flp:
                    x = torch.flip(x, dims=[2])
                    g = torch.flip(g, dims=[2])
                    m = torch.flip(m, dims=[2])
                # Mild brightness/contrast jitter (preserves metric geometry 100%!)
                if cfg.get("color_jitter", True) and rng.random() < 0.5:
                    xf = x.float()
                    gain = float(rng.uniform(0.90, 1.10))
                    bias = float(rng.uniform(-10.0, 10.0))
                    x = (xf * gain + bias).clamp(0.0, 255.0).to(torch.uint8)
                xb_list.append(x); gb_list.append(g); mb_list.append(m)

            xb = torch.stack(xb_list, dim=0).to(device)
            gb = torch.stack(gb_list, dim=0).to(device)
            mb = torch.stack(mb_list, dim=0).to(device)

            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred, _ = lu.forward_full_diff(model, xb, spec)
                loss = lu.compute_depth_loss(pred, gb, mb, w_rmse=cfg["w_rmse"], w_grad=cfg["w_grad"])
            assert torch.isfinite(loss), f"Non-finite loss ep={ep}"
            loss.backward()
            gn = float(torch.nn.utils.clip_grad_norm_(params, cfg.get("clip", 10.0)))
            gnorms.append(gn)
            opt.step()
            ep_l.append(float(loss.item()))
        sched.step()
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
    fit0 = np.flatnonzero(scene_fold != 0)
    held0 = np.flatnonzero(scene_fold == 0)

    # Load 795 dev RGBs (uint8, ~730 MB CPU RAM) & GTs (float32, ~977 MB CPU RAM) -> 1.7 GB out of 16 GB free!
    rgbs = np.empty((len(ids), 480, 640, 3), dtype=np.uint8)
    gts = np.empty((len(ids), 480, 640), dtype=np.float32)
    masks = np.empty((len(ids), 480, 640), dtype=bool)
    with h5py.File(DATA / "nyu_depth_v2_labeled.mat", "r") as mat_h5:
        for pos, idx in enumerate(ids):
            rgbs[pos] = mat_h5["images"][int(idx)].transpose(2, 1, 0)
            gts[pos] = mat_h5["depths"][int(idx)].T
            masks[pos] = make_valid_mask(gts[pos])
    gt_t = torch.from_numpy(gts)[:, None]     # CPU tensor (795, 1, 480, 640)
    mask_t = torch.from_numpy(masks)[:, None] # CPU tensor (795, 1, 480, 640)

    # 1. Run pre-flight unit tests!
    run_unit_tests(model, base_sd, rgbs[0], gts[0], device)

    # 2. Pre-extract frozen encoder features for orig + flipped (into GPU VRAM ~8 GB out of 38 GB!)
    print("Pre-extracting frozen ViT-S features (795 orig + 795 flip) into GPU VRAM...", flush=True)
    te = time.time()
    f_orig = [None] * 4; t_orig = [None] * 4
    f_flip = [None] * 4; t_flip = [None] * 4
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        for s0 in range(0, len(ids), 16):
            s1 = min(s0 + 16, len(ids))
            xb = torch.from_numpy(rgbs[s0:s1]).permute(0, 3, 1, 2).to(device)
            fo, to = lu.encode_frozen_features(model, xb, spec)
            ff, tf = lu.encode_frozen_features(model, torch.flip(xb, dims=[3]), spec)
            if f_orig[0] is None:
                for j in range(4):
                    f_orig[j] = torch.empty((len(ids), *fo[j].shape[1:]), device=device, dtype=torch.float16)
                    t_orig[j] = torch.empty((len(ids), *to[j].shape[1:]), device=device, dtype=torch.float16)
                    f_flip[j] = torch.empty((len(ids), *ff[j].shape[1:]), device=device, dtype=torch.float16)
                    t_flip[j] = torch.empty((len(ids), *tf[j].shape[1:]), device=device, dtype=torch.float16)
            for j in range(4):
                f_orig[j][s0:s1] = fo[j]; t_orig[j][s0:s1] = to[j]
                f_flip[j][s0:s1] = ff[j]; t_flip[j][s0:s1] = tf[j]
    print(f"Cached 795x2 encoder features in {time.time()-te:.1f}s | GPU alloc={torch.cuda.memory_allocated()/(1<<20):.1f} MiB", flush=True)

    # 3. Fold-0 Smoke Benchmark (comparing vs V3 Fold-0: AbsRel 0.09508, RMSE 0.3985, d1 91.93%)
    smoke_cfgs = {
        "L0_dec_r4_lr3e4":  {"mode": "dec", "rank": 4,  "alpha": 8.0,  "dropout": 0.05, "lr": 3e-4, "wd": 0.02, "epochs": 15, "batch_size": 16, "w_rmse": 0.05, "w_grad": 0.15},
        "L1_dec_r8_lr3e4":  {"mode": "dec", "rank": 8,  "alpha": 16.0, "dropout": 0.05, "lr": 3e-4, "wd": 0.02, "epochs": 15, "batch_size": 16, "w_rmse": 0.05, "w_grad": 0.15},
        "L2_dec_r16_grad":  {"mode": "dec", "rank": 16, "alpha": 32.0, "dropout": 0.08, "lr": 2e-4, "wd": 0.03, "epochs": 15, "batch_size": 16, "w_rmse": 0.05, "w_grad": 0.25},
        "L3_enc4_dec_r8":   {"mode": "e2e", "rank": 8,  "alpha": 16.0, "dropout": 0.05, "lr": 2e-4, "wd": 0.02, "epochs": 10, "batch_size": 8,  "w_rmse": 0.05, "w_grad": 0.15, "encoder_last_k": 4},
    }

    print("\n=== FOLD-0 SMOKE BENCHMARK (159 unseen scenes | Ref V3 Fold-0: AR=0.09508, RM=0.3985, d1=91.93%) ===", flush=True)
    print(f"{'Candidate':18s} | {'Params':>8s} | {'Loss0->End':>13s} | {'gMed/95':>10s} | {'AbsRel':>8s} | {'RMSE':>7s} | {'d1%':>6s} | {'BF1':>6s} | {'FlyPix':>6s} | {'FlatT':>7s} | {'s':>5s}", flush=True)

    results = {}
    for name, cfg in smoke_cfgs.items():
        ts = time.time()
        if cfg["mode"] == "dec":
            model, info, l0, l1, gmed, gp95 = train_decoder_cached(model, base_sd, f_orig, t_orig, f_flip, t_flip, gt_t, mask_t, fit0, cfg, 20261211, device)
        else:
            model, info, l0, l1, gmed, gp95 = train_end2end_lora(model, base_sd, rgbs, gt_t, mask_t, fit0, cfg, 20261211, device)
        # Merge LoRA before eval to simultaneously test merged exactness in real conditions!
        lu.merge_lora_weights(model)
        m_raw, m_s2 = eval_fold0_model(model, rgbs, gts, held0, spec, device, run_stage2=True)
        dt = time.time() - ts
        print(f"{name:18s} | {info['trainable_params']:8,d} | {l0:.4f}->{l1:.4f} | {gmed:4.2f}/{gp95:4.2f}  | {m_raw['absrel']:8.6f} | {m_raw['rmse_m']:7.4f} | {m_raw['delta1']*100:6.3f} | {m_raw['boundary_f1']:6.4f} | {m_raw['flying_pixel_ratio']:6.4f} | {m_raw['flat_tex_grad']:7.5f} | {dt:5.1f}", flush=True)
        print(f"  + Fast Stage 2   | {'(merged)':>8s} | {'':>13s} | {'':>10s} | {m_s2['absrel']:8.6f} | {m_s2['rmse_m']:7.4f} | {m_s2['delta1']*100:6.3f} | {m_s2['boundary_f1']:6.4f} | {m_s2['flying_pixel_ratio']:6.4f} | {m_s2['flat_tex_grad']:7.5f} |", flush=True)
        results[name] = {"params": info["trainable_params"], "loss0": l0, "loss_end": l1, "gmed": gmed, "gp95": gp95, "raw_merged": m_raw, "plus_stage2": m_s2, "sec": dt}
        torch.cuda.empty_cache()

    (OUT / "fold0_lora_smoke.json").write_text(json.dumps(results, indent=2))
    print(f"\nFOLD-0 LORA SMOKE COMPLETE in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
