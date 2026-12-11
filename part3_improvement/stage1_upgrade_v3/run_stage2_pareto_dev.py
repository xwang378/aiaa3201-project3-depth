"""Step 5: Fast Vectorized Stage 2 Pareto Sweep on 795 Dev OOF + End-to-End Interleaved A6000 Timing.

100% development-only (795 official trainNdxs, ZERO test access).
Uses stage1_oof_grids.npz produced by Step 4.
"""
from collections import defaultdict
from pathlib import Path
import argparse
import hashlib
import json
import sys
import time

import h5py
import numpy as np
from scipy.io import loadmat
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(Path.cwd() / "part3_improvement/results/edge_aware_v2/scripts"))
import edge_refinement as er_metrics
import fast_edge_refinement as fast
import stage1_heads as sh


import os
ROOT = Path.cwd()
V1 = ROOT / "part3_improvement/results/camera_feature_refiner_v1"
DISK1_OUT = Path(os.environ.get("PROJECT3_V3_OUT_DIR", str(ROOT / "part3_improvement/results/stage1_upgrade_v3")))
S1_OUT = DISK1_OUT / "stage1_cv"
OUT = DISK1_OUT / "stage2_pareto"
DATA = Path("/data/disk1/shared/aiaa3201/project3_depth")
WEIGHTS = Path("/data/disk1/shared/aiaa3201/checkpoints/unidepth_v2_vits14")
DEV_BENCH_INDICES = [2, 121, 247, 367, 481, 613, 749, 889, 997, 1132, 1311, 1439]


def decode_chars(raw) -> str:
    a = np.asarray(raw)
    if a.dtype.kind in "ui":
        return a.reshape(-1, order="F").astype("<u2").tobytes().decode("utf-16-le").rstrip("\x00")
    return b"".join(a.reshape(-1).tolist()).decode("utf-8").rstrip("\x00")


def avg_dict(rows):
    keys = [k for k in rows[0] if k not in ("position", "index", "fold")]
    return {k: float(np.mean([r[k] for r in rows])) for k in keys}


def paired_scene_bootstrap(rows_a, rows_b, scene_by_idx, field: str, n_draws=10000):
    ma = {r["index"]: r[field] for r in rows_a}
    mb = {r["index"]: r[field] for r in rows_b}
    by_s = defaultdict(list)
    for idx in sorted(ma):
        by_s[scene_by_idx[idx]].append(ma[idx] - mb[idx])
    scenes = sorted(by_s)
    s_sum = np.array([sum(by_s[s]) for s in scenes], dtype=np.float64)
    s_cnt = np.array([len(by_s[s]) for s in scenes], dtype=np.float64)
    rng = np.random.Generator(np.random.PCG64(42))
    draws = rng.integers(0, len(scenes), size=(n_draws, len(scenes)))
    diffs = s_sum[draws].sum(axis=1) / s_cnt[draws].sum(axis=1)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    all_d = np.array([ma[i] - mb[i] for i in sorted(ma)])
    return {
        "delta": float(all_d.mean()),
        "ci_95": [float(lo), float(hi)],
        "images_improved_lower": int((all_d < 0).sum()),
        "images_improved_higher": int((all_d > 0).sum()),
    }


def benchmark_e2e_interleaved(selected_s1_cfg: dict, selected_s2_params: dict, device):
    """Interleaved synchronized end-to-end timing on RTX A6000 (12 fixed dev RGBs, 3 warmups, 3 repeats).

    Also verifies hook zero-side-effect on image 0 (checklist item #3).
    """
    sys.path.insert(0, str(ROOT / "third_party/UniDepth"))
    from unidepth.models import UniDepthV2
    backbone = UniDepthV2.from_pretrained(str(WEIGHTS), local_files_only=True).to(device).eval()

    # Load frozen v1 head & dummy-stats selected Stage 1 head (exact architecture for matched timing)
    v1_frozen = json.loads((V1 / "frozen.json").read_text())
    cam = v1_frozen["camera"]

    # Build v1 head + selected Stage 1 head using real fold-0 stats for clean timing
    with h5py.File(V1 / "development.h5", "r") as dev_h5:
        feats_sub = torch.from_numpy(dev_h5["features"][:128]).to(device=device, dtype=torch.float16)
        K_sub = dev_h5["K"][:128]
        z_sub = 0.5 * (np.log(K_sub[:, 0, 0] / 640.0) + np.log(K_sub[:, 1, 1] / 480.0))
        stats_v1 = sh.compute_fold_stats(feats_sub, z_sub, np.arange(128), pca_k=32)
        stats_s1 = sh.compute_fold_stats(feats_sub, z_sub, np.arange(128), pca_k=int(selected_s1_cfg.get("pca_k", 32)))
        del feats_sub

    from smoke_test_stage1 import CANDIDATE_CONFIGS
    v1_head = sh.UnifiedCalibrationHead(stats_v1, CANDIDATE_CONFIGS["C0_v1_control"]).to(device).eval()
    s1_head = sh.UnifiedCalibrationHead(stats_s1, selected_s1_cfg).to(device).eval()

    # Load 12 fixed development RGB images on CPU
    rgbs = []
    with h5py.File(DATA / "nyu_depth_v2_labeled.mat", "r") as mat_h5:
        for idx in DEV_BENCH_INDICES:
            rgbs.append(mat_h5["images"][int(idx)].transpose(2, 1, 0).copy())

    # 1. Verify hook zero-side-effect on first image!
    x0 = torch.from_numpy(rgbs[0]).permute(2, 0, 1).to(device)
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        plain_d = backbone.infer(x0)["depth"].float().squeeze().cpu().numpy()
    captured = {}
    handle = backbone.pixel_decoder.depth_layer.depth_mlp[-1].register_forward_hook(
        lambda m, i, o: captured.update(last=o.detach())
    )
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        hook_d = backbone.infer(x0)["depth"].float().squeeze().cpu().numpy()
    hook_max_diff = float(np.max(np.abs(plain_d - hook_d)))
    print(f"Hook zero-side-effect check: max_diff = {hook_max_diff:.6e} m", flush=True)
    assert hook_max_diff < 1e-4, f"Hook perturbed raw depth: {hook_max_diff}"

    def run_raw(x_u8):
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
            res = backbone.infer(x_u8)
        return res["depth"].float()

    def extract_grid(x_u8):
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
            res = backbone.infer(x_u8)
        depth = res["depth"].float()
        base = res["depth_features"].float()
        local = F.avg_pool2d(captured["last"].float().permute(0, 3, 1, 2), 8)
        grid = torch.cat([
            base, local,
            F.adaptive_avg_pool2d(depth.clamp_min(1e-6).log(), base.shape[-2:]),
            F.adaptive_avg_pool2d(res["confidence"].float().clamp_min(1e-6).log(), base.shape[-2:]),
        ], dim=1).half().float()
        K = res["intrinsics"].float().squeeze(0)
        z_val = 0.5 * (torch.log(K[0, 0] / 640.0) + torch.log(K[1, 1] / 480.0)).view(1)
        return depth, grid, z_val

    def run_v1(x_u8):
        with torch.inference_mode():
            depth, grid, z_val = extract_grid(x_u8)
            log_s, r_grid, _ = v1_head(grid, z_val, cam["b"], cam["a"], cam["zmean"])
            r_up = F.interpolate(r_grid, size=(480, 640), mode="bilinear", align_corners=False)
            return depth * torch.exp(log_s + r_up)

    def run_s1_only(x_u8):
        with torch.inference_mode():
            depth, grid, z_val = extract_grid(x_u8)
            log_s, r_grid, _ = s1_head(grid, z_val, cam["b"], cam["a"], cam["zmean"])
            r_up = F.interpolate(r_grid, size=(480, 640), mode="bilinear", align_corners=False)
            return depth * torch.exp(log_s + r_up)

    def run_s1_plus_s2(x_u8):
        with torch.inference_mode():
            depth, grid, z_val = extract_grid(x_u8)
            log_s, r_grid, _ = s1_head(grid, z_val, cam["b"], cam["a"], cam["zmean"])
            log_d_cam = depth.clamp_min(1e-6).log() + log_s
            rgb_f32 = x_u8.float()[None] / 255.0
            d_final, _ = fast.apply_stage2_fast(log_d_cam, r_grid, rgb_f32, selected_s2_params, use_gate=True)
            return d_final

    # Pre-stage the 12 uint8 RGB tensors on GPU (consistent with v1 efficiency.json: excludes host transfer)
    gpu_xs = [torch.from_numpy(rgb).permute(2, 0, 1).to(device) for rgb in rgbs]

    # Measure peak memory per pipeline separately (exact isolated peak)
    runners = [
        ("raw", run_raw),
        ("v1_camera_mlp", run_v1),
        ("stage1_new_only", run_s1_only),
        ("stage1_plus_fast_stage2", run_s1_plus_s2),
    ]
    peaks = {}
    for rname, fn in runners:
        if rname == "raw":
            handle.remove()
        elif rname == "v1_camera_mlp":
            handle = backbone.pixel_decoder.depth_layer.depth_mlp[-1].register_forward_hook(
                lambda m, i, o: captured.update(last=o.detach())
            )
        # Warmup 3
        for w in range(3):
            _ = fn(gpu_xs[w])
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        _ = fn(gpu_xs[0])
        torch.cuda.synchronize()
        peaks[rname] = float(torch.cuda.max_memory_allocated() / (1 << 20))

    # Interleaved timing across all 4 pipelines (3 repeats x 12 images = 36 paired samples!)
    # Detach hook outside timed window for 'raw' so raw timing has zero hook overhead.
    handle.remove()
    times = {rname: [] for rname, _ in runners}
    for rep in range(3):
        for x_u8 in gpu_xs:
            for rname, fn in runners:
                h_tmp = None
                if rname != "raw":
                    h_tmp = backbone.pixel_decoder.depth_layer.depth_mlp[-1].register_forward_hook(
                        lambda m, i, o: captured.update(last=o.detach())
                    )
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                _ = fn(x_u8)
                torch.cuda.synchronize()
                times[rname].append((time.perf_counter() - t0) * 1000.0)
                if h_tmp is not None:
                    h_tmp.remove()

    out_timing = {
        "gpu": torch.cuda.get_device_name(0),
        "hook_zero_side_effect_max_diff_m": hook_max_diff,
        "samples_per_method": 36,
        "scope": "Interleaved batch-1 GPU compute on 12 fixed dev RGBs (3 warmups, 3 repeats), CUDA synchronized, excludes load/I/O/host transfer/scoring.",
        "methods": {},
    }
    for rname, _ in runners:
        arr = np.array(times[rname])
        out_timing["methods"][rname] = {
            "median_ms": float(np.median(arr)),
            "mean_ms": float(np.mean(arr)),
            "p95_ms": float(np.percentile(arr, 95)),
            "peak_allocated_mib": peaks[rname],
        }
    return out_timing


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--s1-summary", type=str, default=str(S1_OUT / "stage1_round2_summary.json"))
    parser.add_argument("--s1-grids", type=str, default=str(S1_OUT / "stage1_oof_grids_r2.npz"))
    parser.add_argument("--use-best-any", action="store_true")
    args = parser.parse_args()

    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    s1_summary = json.loads(Path(args.s1_summary).read_text())
    grids = np.load(args.s1_grids)
    if args.use_best_any:
        sel_s1_name = str(s1_summary["best_any_scene_cv"])
        sel_log_s = grids["best_any_log_s"]
        sel_r_grid = grids["best_any_r_grid"]
    else:
        sel_s1_name = str(s1_summary["selected_name"])
        sel_log_s = grids["sel_log_s"]
        sel_r_grid = grids["sel_r_grid"]
    sel_s1_cfg = s1_summary["summary"][sel_s1_name]["cfg"]
    print(f"Stage 2 Pareto Sweep on top of Stage 1 winner: {sel_s1_name}", flush=True)

    ids = grids["ids"]
    scene_fold = grids["scene_fold"]

    base_p = {
        "res_r": 8, "eps_d": 2e-3, "eps_rgb": 5e-3, "rgb_weight": 0.5,
        "snap_r": 5, "sigma_c": 0.08, "sigma_s": 5.0, "mode": "weighted_median",
        "gate_r": 3, "tau_lo": 0.12, "tau_hi": 0.26,
        "slope_lo": 0.03, "slope_hi": 0.07, "rgb_lo": 0.04, "rgb_hi": 0.12, "max_shift": 0.25,
    }
    pareto_specs = [
        ("s1_bilinear", "bilinear", {}),
        ("naive_rgb_gf", "naive_gf", {"r": 8, "eps": 1e-3}),
        ("s2_guided_only", "guided_only", base_p),
        ("s2_no_anchor_s07", "fast_s2", {**base_p, "sigma_g": 0.0, "strength": 0.70}),
        ("s2_anc08_s07", "fast_s2", {**base_p, "sigma_g": 0.08, "strength": 0.70}),
        ("s2_anc05_s07", "fast_s2", {**base_p, "sigma_g": 0.05, "strength": 0.70}),
        ("s2_anc03_s07", "fast_s2", {**base_p, "sigma_g": 0.03, "strength": 0.70}),
        ("s2_anc05_s085", "fast_s2", {**base_p, "sigma_g": 0.05, "strength": 0.85}),
        ("s2_ungated", "fast_s2_ungated", {**base_p, "sigma_g": 0.03, "strength": 0.70}),
    ]

    oof_rows = {name: [] for name, _, _ in pareto_specs}
    stage2_ms = {name: [] for name, _, _ in pareto_specs}
    active_fracs = []

    with h5py.File(V1 / "development.h5", "r") as dev_h5, h5py.File(DATA / "nyu_depth_v2_labeled.mat", "r") as mat_h5:
        ds_sc = mat_h5["scenes"]
        sc_vals = ds_sc[()].reshape(-1)
        scene_by_idx = {int(i): decode_chars(mat_h5[sc_vals[int(i)]][()]) for i in ids}

        for pos in range(len(ids)):
            idx = int(ids[pos])
            k = int(scene_fold[pos])
            d_raw = dev_h5["depth"][pos].astype(np.float32)
            rgb = mat_h5["images"][idx].transpose(2, 1, 0).copy()
            gt = mat_h5["depths"][idx].T.copy()
            ctx = er_metrics.GTContext(gt, rgb)

            with torch.inference_mode():
                rgb_t = torch.from_numpy(rgb.astype(np.float32) / 255.0).permute(2, 0, 1)[None].to(device)
                log_d_cam = torch.from_numpy(np.log(np.clip(d_raw, 1e-6, None)))[None, None].to(device) + float(sel_log_s[pos])
                rc_t = torch.from_numpy(sel_r_grid[pos])[None, None].to(device)
                r_bilin = F.interpolate(rc_t, size=(480, 640), mode="bilinear", align_corners=False)

                for name, kind, vp in pareto_specs:
                    if device.type == "cuda":
                        torch.cuda.synchronize()
                    ts = time.perf_counter()
                    if kind == "bilinear":
                        d_pred_t = torch.exp(log_d_cam + r_bilin)
                    elif kind == "naive_gf":
                        d_pred_t = torch.exp(fast.fast_guided_filter(rgb_t, log_d_cam + r_bilin, r=vp["r"], eps=vp["eps"], subsample=1))
                    elif kind == "guided_only":
                        r_up = fast.joint_guided_residual_upsample(rc_t, log_d_cam, rgb_t)
                        d_pred_t = torch.exp(log_d_cam + r_up)
                    elif kind == "fast_s2":
                        d_pred_t, g_t = fast.apply_stage2_fast(log_d_cam, rc_t, rgb_t, vp, use_gate=True)
                        if name == "s2_anc05_s07":
                            active_fracs.append(float((g_t > 1e-4).float().mean().item()))
                    elif kind == "fast_s2_ungated":
                        d_pred_t, _ = fast.apply_stage2_fast(log_d_cam, rc_t, rgb_t, vp, use_gate=False)
                    if device.type == "cuda":
                        torch.cuda.synchronize()
                    stage2_ms[name].append((time.perf_counter() - ts) * 1000.0)

                    pred = d_pred_t.squeeze().cpu().numpy().astype(np.float32)
                    rec = ctx.evaluate(pred)
                    rec["position"] = int(pos)
                    rec["index"] = int(idx)
                    rec["fold"] = int(k)
                    oof_rows[name].append(rec)

            if (pos + 1) % 150 == 0 or pos == len(ids) - 1:
                print(f"  Stage 2 Pareto processed {pos + 1}/795 ({time.time() - t0:.1f}s)", flush=True)

    summary = {name: avg_dict(rows) for name, rows in oof_rows.items()}
    per_fold = {
        str(fk): {name: avg_dict([r for r in rows if r["fold"] == fk]) for name, rows in oof_rows.items()}
        for fk in range(5)
    }

    print("\n=== STAGE 2 PARETO SWEEP ON ALL 795 DEV OOF ===", flush=True)
    print(f"{'Method':20s} | {'AbsRel':>8s} | {'RMSE':>7s} | {'d1%':>6s} | {'BF1':>7s} | {'BandAR':>8s} | {'FlyPix':>7s} | {'FlatTex':>8s} | {'AlphaM':>7s} | {'ms':>5s}", flush=True)
    for name, _, _ in pareto_specs:
        m = summary[name]
        ms = float(np.median(stage2_ms[name]))
        print(f"{name:20s} | {m['absrel']:8.6f} | {m['rmse_m']:7.4f} | {m['delta1']*100:6.3f} | "
              f"{m['boundary_f1']:7.4f} | {m['band_absrel']:8.5f} | {m['flying_pixel_ratio']:7.4f} | "
              f"{m['flat_tex_grad']:8.5f} | {m['alpha_mae']:7.5f} | {ms:5.2f}", flush=True)

    # Strict Pareto selection over s1_bilinear
    b = summary["s1_bilinear"]
    strict_dom, near_dom = [], []
    for name, kind, vp in pareto_specs:
        if kind != "fast_s2":
            continue
        m = summary[name]
        bf1_folds = sum(1 for fk in range(5) if per_fold[str(fk)][name]["boundary_f1"] > per_fold[str(fk)]["s1_bilinear"]["boundary_f1"])
        fly_folds = sum(1 for fk in range(5) if per_fold[str(fk)][name]["flying_pixel_ratio"] < per_fold[str(fk)]["s1_bilinear"]["flying_pixel_ratio"])
        if bf1_folds == 5 and fly_folds == 5 and m["flat_tex_grad"] <= b["flat_tex_grad"] * 1.01 and m["alpha_mae"] <= b["alpha_mae"]:
            if m["absrel"] <= b["absrel"] and m["rmse_m"] <= b["rmse_m"] and m["delta1"] >= b["delta1"]:
                strict_dom.append((name, vp, m))
            elif m["absrel"] <= b["absrel"] and m["rmse_m"] <= b["rmse_m"] + 0.0003 and m["delta1"] >= b["delta1"]:
                near_dom.append((name, vp, m))
    pool = strict_dom if strict_dom else near_dom
    assert pool, "No eligible Stage 2 Pareto candidate found!"

    def p_score(x):
        m = x[2]
        return (
            (m["boundary_f1"] - b["boundary_f1"]) / b["boundary_f1"]
            + (b["flying_pixel_ratio"] - m["flying_pixel_ratio"]) / b["flying_pixel_ratio"]
            + (b["band_absrel"] - m["band_absrel"]) / b["band_absrel"]
        )

    sel_s2_name, sel_s2_params, _ = max(pool, key=p_score)
    print(f"\n>>> SELECTED STAGE 2 PARETO WINNER: {sel_s2_name} (strict_dom={[x[0] for x in strict_dom]}, near_dom={[x[0] for x in near_dom]})", flush=True)

    # Contrasts of selected Stage 2 vs s1_bilinear and naive_rgb_gf
    contrasts = {}
    for field in ("absrel", "rmse_m", "delta1", "boundary_f1", "band_absrel", "flying_pixel_ratio", "flat_tex_grad", "alpha_mae", "trans_alpha_mae"):
        contrasts[f"sel_minus_s1::{field}"] = paired_scene_bootstrap(oof_rows[sel_s2_name], oof_rows["s1_bilinear"], scene_by_idx, field)
        contrasts[f"sel_minus_naive_gf::{field}"] = paired_scene_bootstrap(oof_rows[sel_s2_name], oof_rows["naive_rgb_gf"], scene_by_idx, field)

    # Run End-to-End Interleaved A6000 Timing + Hook zero-side-effect check!
    print("\n=== END-TO-END INTERLEAVED A6000 TIMING & HOOK VERIFICATION ===", flush=True)
    e2e_timing = benchmark_e2e_interleaved(sel_s1_cfg, sel_s2_params, device)
    print(json.dumps(e2e_timing, indent=2), flush=True)

    report = {
        "scope": "Stage 2 vectorized Pareto sweep on 795 dev OOF + end-to-end interleaved A6000 timing.",
        "elapsed_sec": float(time.time() - t0),
        "stage1_selected": sel_s1_name,
        "stage2_selected": sel_s2_name,
        "stage2_params": sel_s2_params,
        "strict_pareto_dominators": [x[0] for x in strict_dom],
        "near_pareto_dominators": [x[0] for x in near_dom],
        "mean_gate_active_fraction": float(np.mean(active_fracs)),
        "stage2_median_ms": {k: float(np.median(v)) for k, v in stage2_ms.items()},
        "summary_795": summary,
        "per_fold_795": per_fold,
        "contrasts": contrasts,
        "e2e_interleaved_timing": e2e_timing,
    }
    (OUT / "stage2_pareto_summary.json").write_text(json.dumps(report, indent=2))
    print(f"STEP 5 COMPLETE in {time.time() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
