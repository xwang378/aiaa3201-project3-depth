"""Step 4 & 5: Full 10-Fold Dual-CV for V4 Boundary-Preserving Geometric LoRA (S4_enc4_geo_r8_d3)
+ Fast Vectorized Stage 2 Verification + Interleaved Merged-LoRA E2E RTX A6000 Timing.

100% development-only (795 official trainNdxs, ZERO test access).
All outputs saved strictly to /tmp/xwang378_lora_v4/ (avoiding full /data/disk2).
"""
from collections import defaultdict
import os
from pathlib import Path
import hashlib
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
OUT = Path(os.environ.get("PROJECT3_OUT_DIR", str(ROOT / "part3_improvement/results/lora_v4/dual_cv")))
DEV_BENCH_INDICES = [2, 121, 247, 367, 481, 613, 749, 889, 997, 1132, 1311, 1439]

V4_CFG = {
    "name": "S4_enc4_geo_r8_d3",
    "rank": 8,
    "alpha": 16.0,
    "dropout": 0.05,
    "encoder_last_k": 4,
    "adapt_camera_layer": True,
    "adapt_conv": False,
    "lr": 1.2e-4,
    "wd": 0.02,
    "epochs": 10,
    "batch_size": 8,
    "w_rmse": 0.05,
    "w_edge_distill": 0.35,
    "clip_grad": 2.0,
}

STAGE2_PARAMS = {
    "res_r": 8, "eps_d": 2e-3, "eps_rgb": 5e-3, "rgb_weight": 0.5,
    "snap_r": 5, "sigma_c": 0.08, "sigma_s": 5.0, "mode": "weighted_median",
    "gate_r": 3, "tau_lo": 0.12, "tau_hi": 0.26,
    "slope_lo": 0.03, "slope_hi": 0.07, "rgb_lo": 0.04, "rgb_hi": 0.12,
    "max_shift": 0.25, "sigma_g": 0.05, "strength": 0.70,
}


def decode_chars(raw) -> str:
    a = np.asarray(raw)
    if a.dtype.kind in "ui":
        return a.reshape(-1, order="F").astype("<u2").tobytes().decode("utf-16-le").rstrip("\x00")
    return b"".join(a.reshape(-1).tolist()).decode("utf-8").rstrip("\x00")


def read_mat_strings(handle, field: str, n: int):
    ds = handle[field]
    vals = ds[()].reshape(-1)
    assert vals.size == n
    if h5py.check_dtype(ref=ds.dtype) is not None:
        return [decode_chars(handle[ref][()]) for ref in vals]
    return [decode_chars(np.asarray(v)) for v in vals]


def assign_groups_greedy(group_names, n_folds=5):
    grouped = defaultdict(list)
    for pos, g in enumerate(group_names):
        grouped[g].append(pos)
    alphabetic = sorted(grouped)
    rng = np.random.Generator(np.random.PCG64(42))
    shuffled = [alphabetic[int(i)] for i in rng.permutation(len(alphabetic))]
    order = sorted(shuffled, key=lambda name: -len(grouped[name]))
    img_counts, grp_counts = [0] * n_folds, [0] * n_folds
    assign = {}
    for name in order:
        k = min(range(n_folds), key=lambda f: (img_counts[f], grp_counts[f], f))
        assign[name] = k
        img_counts[k] += len(grouped[name])
        grp_counts[k] += 1
    return np.array([assign[g] for g in group_names], dtype=int)


def make_valid_mask(gt: np.ndarray) -> np.ndarray:
    m = np.zeros((480, 640), dtype=bool)
    m[45:471, 41:601] = True
    m &= np.isfinite(gt) & (gt > 0.001) & (gt < 10.0)
    return m


def score_basic(pred: np.ndarray, gt: np.ndarray, mask: np.ndarray):
    p = np.clip(pred[mask].astype(np.float64), 0.001, 10.0)
    g = gt[mask].astype(np.float64)
    return {
        "absrel": float(np.mean(np.abs(p - g) / g)),
        "rmse_m": float(np.sqrt(np.mean((p - g) ** 2))),
        "delta1": float(np.mean(np.maximum(p / g, g / p) < 1.25)),
    }


def apply_stage2_direct(depth_b1hw: torch.Tensor, rgb_b3hw_f32: torch.Tensor, params: dict, use_gate: bool = True):
    """Direct Stage 2 snapping when Stage 1 is merged into backbone (no 35x46 residual -> skips guided upsample!)."""
    log_d0 = depth_b1hw.float().clamp_min(1e-6).log()
    out_log, gate = fast.anchor_color_guided_snapping_fast(
        log_d0, rgb_b3hw_f32,
        radius=int(params.get("snap_r", 5)),
        sigma_c=float(params.get("sigma_c", 0.08)),
        sigma_s=float(params.get("sigma_s", 5.0)),
        sigma_g=float(params.get("sigma_g", 0.05)),
        sigma_d=float(params.get("sigma_d", 0.0)),
        mode=str(params.get("mode", "weighted_median")),
        strength=float(params.get("strength", 0.70)),
        use_gate=use_gate,
        gate_r=int(params.get("gate_r", 3)),
        tau_lo=float(params.get("tau_lo", 0.12)),
        tau_hi=float(params.get("tau_hi", 0.26)),
        slope_lo=float(params.get("slope_lo", 0.03)),
        slope_hi=float(params.get("slope_hi", 0.07)),
        rgb_lo=float(params.get("rgb_lo", 0.04)),
        rgb_hi=float(params.get("rgb_hi", 0.12)),
        max_shift=float(params.get("max_shift", 0.25)),
        iters=int(params.get("iters", 1)),
        underflow_thresh=1e-20,
    )
    return torch.exp(out_log), gate


def compute_sharp_loss(pred: torch.Tensor, gt: torch.Tensor, raw_d: torch.Tensor, mask: torch.Tensor, cfg: dict):
    pred_c = pred.float().clamp(0.001, 10.0)
    gt_f = gt.float()
    m_f = mask.float()
    cnt = m_f.sum(dim=(1, 2, 3)).clamp_min(1.0)
    loss = ((((pred_c - gt_f).abs() / gt_f.clamp_min(1e-3)) * m_f).sum(dim=(1, 2, 3)) / cnt).mean()
    if cfg["w_rmse"] > 0:
        loss = loss + cfg["w_rmse"] * torch.sqrt((((pred_c - gt_f) ** 2) * m_f).sum(dim=(1, 2, 3)) / cnt + 1e-8).mean()
    if cfg["w_edge_distill"] > 0:
        loss = loss + cfg["w_edge_distill"] * lu.multiscale_log_grad_loss(pred_c, raw_d.float().clamp(0.001, 10.0), mask)
    return loss


def train_s4_fold(model, base_sd, rgbs, gt_t, mask_t, raw_orig, raw_flip, fit_idx, cfg, seed, device):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    lu.unwrap_and_reset(model, base_sd)
    info = lu.inject_lora(
        model, rank=cfg["rank"], alpha=cfg["alpha"], dropout=cfg["dropout"],
        encoder_last_k=cfg["encoder_last_k"],
        adapt_camera_layer=cfg["adapt_camera_layer"], adapt_conv=cfg["adapt_conv"],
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
    for ep in range(epochs):
        perm = rng.permutation(fit_idx)
        ep_l = []
        for batch in np.array_split(perm, steps_per_ep):
            flips = rng.random(len(batch)) < 0.5
            xb_l, gb_l, mb_l, rb_l = [], [], [], []
            for i, flp in zip(batch, flips):
                x = torch.from_numpy(rgbs[i]).permute(2, 0, 1)
                g, m = gt_t[i], mask_t[i]
                if flp:
                    x = torch.flip(x, dims=[2])
                    g = torch.flip(g, dims=[2])
                    m = torch.flip(m, dims=[2])
                    r = raw_flip[i]
                else:
                    r = raw_orig[i]
                if rng.random() < 0.5:
                    x = (x.float() * float(rng.uniform(0.92, 1.08)) + float(rng.uniform(-8.0, 8.0))).clamp(0.0, 255.0).to(torch.uint8)
                xb_l.append(x); gb_l.append(g); mb_l.append(m); rb_l.append(r)

            xb = torch.stack(xb_l, dim=0).to(device)
            gb = torch.stack(gb_l, dim=0).to(device)
            mb = torch.stack(mb_l, dim=0).to(device)
            rb = torch.stack(rb_l, dim=0).to(device)

            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred, _ = lu.forward_full_diff(model, xb, spec)
                loss = compute_sharp_loss(pred, gb, rb, mb, cfg)
            assert torch.isfinite(loss), f"Non-finite loss ep={ep}"
            loss.backward()
            gn = float(torch.nn.utils.clip_grad_norm_(params, cfg["clip_grad"]))
            assert np.isfinite(gn), f"Non-finite grad norm ep={ep}"
            opt.step()
            sched.step()
            ep_l.append(float(loss.item()))
        ml = float(np.mean(ep_l))
        if l0 is None: l0 = ml
        l1 = ml
    model.eval()
    lu.merge_lora_weights(model)
    return info, l0, l1


def avg_rows(rows):
    keys = [k for k in rows[0] if k not in ("position", "index", "fold")]
    return {k: float(np.mean([r[k] for r in rows])) for k in keys}


def benchmark_merged_e2e(model, base_sd, rgbs_all, ids, device):
    """Synchronized interleaved RTX A6000 timing (36 paired samples):
    Raw UniDepthV2 vs V4 Merged LoRA vs V4 Merged LoRA + Direct Fast Stage 2 (no guided residual needed!)."""
    id_to_pos = {int(i): p for p, i in enumerate(ids)}
    gpu_xs = [torch.from_numpy(rgbs_all[id_to_pos[idx]]).permute(2, 0, 1).to(device) for idx in DEV_BENCH_INDICES]

    # Note: V4 merged LoRA has identical layer graph to Raw UniDepthV2!
    # So we time vanilla model.infer(x) and model.infer(x) + direct Fast Stage 2!
    lu.unwrap_and_reset(model, base_sd)
    spec = lu.get_nyu_preprocess_spec(model)

    def run_merged_only(x_u8):
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
            return model.infer(x_u8)["depth"].float()

    def run_merged_plus_s2(x_u8):
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
            d = model.infer(x_u8)["depth"].float()
        with torch.inference_mode():
            rgb_f32 = x_u8.float()[None] / 255.0
            d_s2, _ = apply_stage2_direct(d, rgb_f32, STAGE2_PARAMS, use_gate=True)
            return d_s2

    runners = [("merged_lora_only", run_merged_only), ("merged_lora_plus_fast_s2", run_merged_plus_s2)]
    peaks = {}
    for rname, fn in runners:
        for w in range(3):
            _ = fn(gpu_xs[w])
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        _ = fn(gpu_xs[0])
        torch.cuda.synchronize()
        peaks[rname] = float(torch.cuda.max_memory_allocated() / (1 << 20))

    times = {rname: [] for rname, _ in runners}
    for _rep in range(3):
        for x_u8 in gpu_xs:
            for rname, fn in runners:
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                _ = fn(x_u8)
                torch.cuda.synchronize()
                times[rname].append((time.perf_counter() - t0) * 1000.0)

    return {
        "gpu": torch.cuda.get_device_name(0),
        "samples_per_method": 36,
        "methods": {
            rname: {
                "median_ms": float(np.median(times[rname])),
                "mean_ms": float(np.mean(times[rname])),
                "p95_ms": float(np.percentile(times[rname], 95)),
                "peak_allocated_mib": peaks[rname],
            }
            for rname, _ in runners
        },
    }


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

    rgbs = np.empty((len(ids), 480, 640, 3), dtype=np.uint8)
    gts = np.empty((len(ids), 480, 640), dtype=np.float32)
    masks = np.empty((len(ids), 480, 640), dtype=bool)
    with h5py.File(DATA / "nyu_depth_v2_labeled.mat", "r") as mat_h5:
        all_scenes = read_mat_strings(mat_h5, "scenes", 1449)
        all_types = read_mat_strings(mat_h5, "sceneTypes", 1449)
        dev_scenes = [all_scenes[int(i)] for i in ids]
        dev_types = [all_types[int(i)] for i in ids]
        type_fold = assign_groups_greedy(dev_types, n_folds=5)
        for pos, idx in enumerate(ids):
            rgbs[pos] = mat_h5["images"][int(idx)].transpose(2, 1, 0)
            gts[pos] = mat_h5["depths"][int(idx)].T
            masks[pos] = make_valid_mask(gts[pos])
    gt_t = torch.from_numpy(gts)[:, None]
    mask_t = torch.from_numpy(masks)[:, None]

    # Pre-extract pretrained D_raw (orig + flip) once (~18s, 976 MB CPU RAM)
    raw_orig = torch.empty((len(ids), 1, 480, 640), dtype=torch.float16)
    raw_flip = torch.empty((len(ids), 1, 480, 640), dtype=torch.float16)
    raw_ar_by_idx = {}
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        for s0 in range(0, len(ids), 16):
            s1 = min(s0 + 16, len(ids))
            xb = torch.from_numpy(rgbs[s0:s1]).permute(0, 3, 1, 2).to(device)
            do, _ = lu.forward_full_diff(model, xb, spec)
            df, _ = lu.forward_full_diff(model, torch.flip(xb, dims=[3]), spec)
            raw_orig[s0:s1] = do.half().cpu()
            raw_flip[s0:s1] = df.half().cpu()
            for j, pos in enumerate(range(s0, s1)):
                raw_ar_by_idx[int(ids[pos])] = score_basic(do[j, 0].float().cpu().numpy(), gts[pos], masks[pos])["absrel"]
    print(f"Pre-extracted raw_orig/flip in {time.time()-t0:.1f}s | Raw dev AbsRel={np.mean(list(raw_ar_by_idx.values())):.6f}", flush=True)

    # Verify direct Stage 2 == apply_stage2_fast(zero_r) bit-for-bit on image 0!
    with torch.inference_mode():
        d0_t = raw_orig[0:1].float().to(device)
        rgb0_t = torch.from_numpy(rgbs[0].astype(np.float32) / 255.0).permute(2, 0, 1)[None].to(device)
        out_dir, g_dir = apply_stage2_direct(d0_t, rgb0_t, STAGE2_PARAMS, use_gate=True)
        out_old, _ = fast.apply_stage2_fast(d0_t.clamp_min(1e-6).log(), torch.zeros((1, 1, 35, 46), device=device), rgb0_t, STAGE2_PARAMS, use_gate=True)
        s2_diff = (out_dir - out_old).abs().max().item()
        print(f"Direct Stage 2 vs zero-residual Stage 2 max_diff = {s2_diff:.2e} m", flush=True)
        assert s2_diff == 0.0

    # ---- PART A: 5-Fold Scene-Grouped CV (249 unseen scenes, full 8 metrics!) ----
    print("\n=== PART A: 5-FOLD SCENE-GROUPED CV (249 unseen scenes, V4 S4_enc4_geo_r8_d3) ===", flush=True)
    scene_rows_m, scene_rows_s2 = [], []
    scene_fold_m, scene_fold_s2 = {}, {}
    active_fracs = []
    n_trainable = None

    for k in range(5):
        tf = time.time()
        fit_i = np.flatnonzero(scene_fold != k)
        held_i = np.flatnonzero(scene_fold == k)
        info, l0, l1 = train_s4_fold(model, base_sd, rgbs, gt_t, mask_t, raw_orig, raw_flip, fit_i, V4_CFG, 20261211 + 100 * k, device)
        n_trainable = info["trainable_params"]

        rk_m, rk_s2 = [], []
        with torch.inference_mode():
            for pos in held_i:
                pos = int(pos); idx = int(ids[pos])
                rgb, gt = rgbs[pos], gts[pos]
                x = torch.from_numpy(rgb).permute(2, 0, 1).to(device)
                with torch.autocast("cuda", dtype=torch.float16):
                    pred_t = model.infer(x)["depth"].float()
                pred_np = pred_t.squeeze().cpu().numpy()
                assert np.isfinite(pred_np).all() and (pred_np > 0).all()
                ctx = er_metrics.GTContext(gt, rgb)
                rm = ctx.evaluate(pred_np.astype(np.float32))
                rm.update({"position": pos, "index": idx, "fold": k})
                rk_m.append(rm)

                rgb_f32 = x.float()[None] / 255.0
                d_s2, g_t = apply_stage2_direct(pred_t, rgb_f32, STAGE2_PARAMS, use_gate=True)
                active_fracs.append(float((g_t > 1e-4).float().mean().item()))
                rs2 = ctx.evaluate(d_s2.squeeze().cpu().numpy().astype(np.float32))
                rs2.update({"position": pos, "index": idx, "fold": k})
                rk_s2.append(rs2)

        scene_rows_m.extend(rk_m); scene_rows_s2.extend(rk_s2)
        scene_fold_m[str(k)] = avg_rows(rk_m)
        scene_fold_s2[str(k)] = avg_rows(rk_s2)
        am, a2 = scene_fold_m[str(k)], scene_fold_s2[str(k)]
        sev = sum(1 for r in rk_s2 if (r["absrel"] - raw_ar_by_idx[r["index"]]) > 0.05)
        print(f"Scene Fold {k} ({time.time()-tf:.0f}s, loss {l0:.4f}->{l1:.4f}) | "
              f"Merged: AR={am['absrel']:.6f} RM={am['rmse_m']:.4f} d1={am['delta1']*100:.2f}% BF1={am['boundary_f1']:.4f} Fly={am['flying_pixel_ratio']:.4f} | "
              f"+S2: AR={a2['absrel']:.6f} BF1={a2['boundary_f1']:.4f} Fly={a2['flying_pixel_ratio']:.4f} FlatT={a2['flat_tex_grad']:.5f} Sev={sev}", flush=True)
        (OUT / "progress_scene.json").write_text(json.dumps({"completed_scene_fold": k, "scene_fold_merged": scene_fold_m, "scene_fold_s2": scene_fold_s2}, indent=2))
        torch.cuda.empty_cache()

    scn_agg_m = avg_rows(scene_rows_m)
    scn_agg_s2 = avg_rows(scene_rows_s2)
    sev_scn = sum(1 for r in scene_rows_s2 if (r["absrel"] - raw_ar_by_idx[r["index"]]) > 0.05)
    print(f"\n>>> 5-FOLD SCENE-CV OOF (795 imgs): Merged AR={scn_agg_m['absrel']:.6f} RM={scn_agg_m['rmse_m']:.4f} d1={scn_agg_m['delta1']*100:.3f}% BF1={scn_agg_m['boundary_f1']:.4f} Fly={scn_agg_m['flying_pixel_ratio']:.4f} | "
          f"+S2 AR={scn_agg_s2['absrel']:.6f} RM={scn_agg_s2['rmse_m']:.4f} d1={scn_agg_s2['delta1']*100:.3f}% BF1={scn_agg_s2['boundary_f1']:.4f} Fly={scn_agg_s2['flying_pixel_ratio']:.4f} FlatT={scn_agg_s2['flat_tex_grad']:.5f} Alpha={scn_agg_s2['alpha_mae']:.5f} Sev={sev_scn}", flush=True)

    # ---- PART B: 5-Fold 27-Category Leave-Room-Type-Out CV (ZERO room-category overlap!) ----
    print("\n=== PART B: 5-FOLD 27-CLASS LEAVE-ROOM-TYPE-OUT CV (zero category overlap!) ===", flush=True)
    type_rows_m = []
    type_fold_m = {}
    for k in range(5):
        tf = time.time()
        fit_i = np.flatnonzero(type_fold != k)
        held_i = np.flatnonzero(type_fold == k)
        _, l0, l1 = train_s4_fold(model, base_sd, rgbs, gt_t, mask_t, raw_orig, raw_flip, fit_i, V4_CFG, 20261299 + 100 * k, device)
        rk = []
        with torch.inference_mode():
            for pos in held_i:
                pos = int(pos); idx = int(ids[pos])
                x = torch.from_numpy(rgbs[pos]).permute(2, 0, 1).to(device)
                with torch.autocast("cuda", dtype=torch.float16):
                    pred_np = model.infer(x)["depth"].float().squeeze().cpu().numpy()
                sc = score_basic(pred_np, gts[pos], masks[pos])
                sc.update({"position": pos, "index": idx, "fold": k})
                rk.append(sc)
        type_rows_m.extend(rk)
        type_fold_m[str(k)] = avg_rows(rk)
        at = type_fold_m[str(k)]
        print(f"Type Fold {k} ({time.time()-tf:.0f}s, loss {l0:.4f}->{l1:.4f}) | AR={at['absrel']:.6f} RM={at['rmse_m']:.4f} d1={at['delta1']*100:.2f}%", flush=True)
        (OUT / "progress_type.json").write_text(json.dumps({"completed_type_fold": k, "type_fold_merged": type_fold_m}, indent=2))
        torch.cuda.empty_cache()

    typ_agg_m = avg_rows(type_rows_m)
    sev_typ = sum(1 for r in type_rows_m if (r["absrel"] - raw_ar_by_idx[r["index"]]) > 0.05)
    print(f"\n>>> 27-CLASS UNSEEN-ROOM-TYPE CV OOF (795 imgs): AR={typ_agg_m['absrel']:.6f} RM={typ_agg_m['rmse_m']:.4f} d1={typ_agg_m['delta1']*100:.3f}% Sev={sev_typ}", flush=True)

    # ---- PART C: Interleaved Merged-LoRA E2E RTX A6000 Timing ----
    print("\n=== PART C: INTERLEAVED MERGED-LORA E2E RTX A6000 TIMING ===", flush=True)
    e2e_timing = benchmark_merged_e2e(model, base_sd, rgbs, ids, device)
    print(json.dumps(e2e_timing, indent=2), flush=True)

    report = {
        "scope": "V4 S4_enc4_geo_r8_d3 Full 10-Fold Dual-CV (795 official dev images, ZERO test access) + Interleaved E2E Timing.",
        "elapsed_sec": float(time.time() - t0),
        "cfg": V4_CFG,
        "stage2_params": STAGE2_PARAMS,
        "trainable_params": n_trainable,
        "mean_gate_active_fraction": float(np.mean(active_fracs)),
        "scene_cv_merged": scn_agg_m,
        "scene_cv_plus_s2": scn_agg_s2,
        "scene_cv_severe_reg_vs_raw": int(sev_scn),
        "scene_per_fold_merged": scene_fold_m,
        "scene_per_fold_s2": scene_fold_s2,
        "unseen_type_cv_merged": typ_agg_m,
        "unseen_type_severe_reg_vs_raw": int(sev_typ),
        "type_per_fold_merged": type_fold_m,
        "e2e_interleaved_timing": e2e_timing,
    }
    (OUT / "v4_dual_cv_summary.json").write_text(json.dumps(report, indent=2))
    (OUT / "v4_dual_cv_per_image.json").write_text(json.dumps({
        "scene_merged": scene_rows_m, "scene_s2": scene_rows_s2, "type_merged": type_rows_m,
    }))
    print(f"\nV4 DUAL-CV + E2E TIMING COMPLETE in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
