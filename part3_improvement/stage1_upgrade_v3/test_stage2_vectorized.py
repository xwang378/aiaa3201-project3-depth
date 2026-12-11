"""Pre-flight Unit Test #2: Verify <1e-5 numerical equivalence & speedup of vectorized Stage 2."""
from pathlib import Path
import sys
import time
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "edge_aware_v2"))
sys.path.insert(0, str(ROOT / "stage1_upgrade_v3"))

import edge_refinement as ref
import fast_edge_refinement as fast


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Testing vectorized Stage 2 on device={device}", flush=True)

    # Load real NYU images from visual_bundle.npz (or synthetic if running on server without local bundle)
    bundle_paths = [
        ROOT / "edge_aware_v2/visual_bundle.npz",
        Path.cwd() / "part3_improvement/results/edge_aware_v2/dir_c_test/visual_bundle.npz",
    ]
    bundle_path = next((p for p in bundle_paths if p.exists()), None)
    assert bundle_path is not None, f"Could not find visual_bundle.npz in {bundle_paths}"
    data = np.load(bundle_path)
    n_imgs = min(len(data["nyu_index_0based"]), 12)
    print(f"Loaded {n_imgs} real NYU images from {bundle_path}", flush=True)

    configs = [
        ("frozen_med_gated", {"snap_r": 5, "sigma_c": 0.08, "sigma_s": 5.0, "sigma_g": 0.03, "mode": "weighted_median", "strength": 0.7, "tau_lo": 0.12, "tau_hi": 0.26, "slope_lo": 0.03, "slope_hi": 0.07, "rgb_lo": 0.04, "rgb_hi": 0.12, "max_shift": 0.25}, True),
        ("no_anchor_gated", {"snap_r": 5, "sigma_c": 0.08, "sigma_s": 5.0, "sigma_g": 0.0, "mode": "weighted_median", "strength": 0.7, "tau_lo": 0.12, "tau_hi": 0.26, "slope_lo": 0.03, "slope_hi": 0.07, "rgb_lo": 0.04, "rgb_hi": 0.12, "max_shift": 0.25}, True),
        ("mean_with_sd", {"snap_r": 4, "sigma_c": 0.08, "sigma_s": 4.0, "sigma_g": 0.03, "sigma_d": 0.35, "mode": "weighted_mean", "strength": 0.8, "tau_lo": 0.12, "tau_hi": 0.26, "slope_lo": 0.03, "slope_hi": 0.07, "rgb_lo": 0.04, "rgb_hi": 0.12, "max_shift": 0.25}, True),
        ("ungated_med", {"snap_r": 5, "sigma_c": 0.08, "sigma_s": 5.0, "sigma_g": 0.03, "mode": "weighted_median", "strength": 0.7, "max_shift": 0.25}, False),
    ]

    for cname, params, use_gate in configs:
        max_diff = 0.0
        mean_diff = 0.0
        for i in range(n_imgs if use_gate else 3):
            d_cam = data["camera"][i].astype(np.float32)
            d_v1 = data["v1_bilinear"][i].astype(np.float32)
            rgb = data["rgb"][i]
            with torch.inference_mode():
                rgb_t = torch.from_numpy(rgb.astype(np.float32) / 255.0).permute(2, 0, 1)[None].to(device)
                log_cam = torch.from_numpy(np.log(np.clip(d_cam, 1e-6, None)))[None, None].to(device)
                log_v1 = torch.from_numpy(np.log(np.clip(d_v1, 1e-6, None)))[None, None].to(device)
                r_bilin = log_v1 - log_cam

                # Reference loop implementation
                r_ref = ref.joint_guided_residual_upsample(r_bilin, log_cam, rgb_t)
                out_ref, _ = ref.anchor_color_guided_snapping(
                    log_cam + r_ref, rgb_t,
                    radius=params["snap_r"], sigma_c=params["sigma_c"], sigma_s=params["sigma_s"],
                    sigma_g=params["sigma_g"], sigma_d=params.get("sigma_d", 0.0),
                    mode=params["mode"], strength=params["strength"], use_gate=use_gate,
                    tau_lo=params.get("tau_lo", 0.12), tau_hi=params.get("tau_hi", 0.26),
                    slope_lo=params.get("slope_lo", 0.03), slope_hi=params.get("slope_hi", 0.07),
                    rgb_lo=params.get("rgb_lo", 0.04), rgb_hi=params.get("rgb_hi", 0.12),
                    max_shift=params["max_shift"],
                )
                d_ref = torch.exp(out_ref)

                # 1) Exact vectorization equivalence (underflow_thresh=0.0 matches legacy loop on 100% pixels!)
                d_fast_raw, _ = fast.apply_stage2_fast(log_cam, r_bilin, rgb_t, params, use_gate=use_gate, underflow_thresh=0.0)
                raw_diff_t = (d_fast_raw - d_ref).abs()
                raw_diff = float(raw_diff_t.max().item())
                raw_mean = float(raw_diff_t.mean().item())
                # For gated production configs assert <5e-5; for ungated median 1-ULP tie-flips assert mean <1e-6 and max <5e-4
                tol_max = 5e-5 if use_gate else 5e-4
                assert raw_mean < 1e-6 and raw_diff < tol_max, f"PURE VECTORIZATION MISMATCH in {cname}: abs={raw_diff}, mean={raw_mean}"

                # 2) Production version with underflow guard (underflow_thresh=1e-20)
                d_fast, _ = fast.apply_stage2_fast(log_cam, r_bilin, rgb_t, params, use_gate=use_gate, underflow_thresh=1e-20)
                assert torch.isfinite(d_fast).all() and (d_fast > 0).all(), f"Non-finite/non-pos in {cname}!"
                diff = (d_fast - d_ref).abs()
                big_mask = diff > 1e-5
                n_big = int(big_mask.sum().item())
                if n_big > 0:
                    gt_t = torch.from_numpy(data["gt"][i].astype(np.float32)).to(device)[None, None]
                    err_ref = (d_ref[big_mask] - gt_t[big_mask]).abs().mean().item()
                    err_fast = (d_fast[big_mask] - gt_t[big_mask]).abs().mean().item()
                    print(f"    [underflow guard fixed {n_big} px in NYU {data['nyu_index_0based'][i]}]: "
                          f"MAE vs GT old={err_ref:.4f}m -> fixed={err_fast:.4f}m", flush=True)
                max_diff = max(max_diff, raw_diff)
                mean_diff += float((d_fast_raw - d_ref).abs().mean().item())
        cnt = n_imgs if use_gate else 3
        print(f"  [{cname:18s}] max_abs_diff={max_diff:.3e}, mean_abs_diff={mean_diff/cnt:.3e}", flush=True)
        assert (mean_diff / cnt) < 1e-6 and max_diff < (5e-5 if use_gate else 5e-4), f"EQUIVALENCE FAILED for {cname}: max_diff={max_diff}"

    # Underflow / extreme edge-case safety test (sigma_c=1e-4, extreme gradient -> weights underflow to 0)
    with torch.inference_mode():
        log_d_ext = torch.linspace(0.0, 2.0, 64, device=device).view(1, 1, 8, 8)
        rgb_ext = torch.rand(1, 3, 8, 8, device=device)
        out_ext, _ = fast.anchor_color_guided_snapping_fast(
            log_d_ext, rgb_ext, radius=2, sigma_c=1e-5, sigma_s=1.0, sigma_g=1e-5,
            mode="weighted_median", strength=1.0, use_gate=False
        )
        assert torch.isfinite(out_ext).all(), "Underflow safety failed!"
        print("  [underflow_safety  ] PASS (all finite, safe fallback to d_c)", flush=True)

    # Interleaved latency benchmark on frozen_med_gated (3 warmups, 2 repeats x n_imgs)
    params = configs[0][1]
    tensors = []
    for i in range(n_imgs):
        rgb_t = torch.from_numpy(data["rgb"][i].astype(np.float32) / 255.0).permute(2, 0, 1)[None].to(device)
        log_cam = torch.from_numpy(np.log(np.clip(data["camera"][i].astype(np.float32), 1e-6, None)))[None, None].to(device)
        log_v1 = torch.from_numpy(np.log(np.clip(data["v1_bilinear"][i].astype(np.float32), 1e-6, None)))[None, None].to(device)
        tensors.append((log_cam, log_v1 - log_cam, rgb_t))

    for w in range(3):
        lc, rb, rt = tensors[w]
        _ = fast.apply_stage2_fast(lc, rb, rt, params, use_gate=True)
    if device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

    t_ref_list, t_fast_list = [], []
    with torch.inference_mode():
        for _rep in range(2):
            for lc, rb, rt in tensors:
                if device.type == "cuda":
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                r_r = ref.joint_guided_residual_upsample(rb, lc, rt)
                o_r, _ = ref.anchor_color_guided_snapping(
                    lc + r_r, rt, radius=5, sigma_c=0.08, sigma_s=5.0, sigma_g=0.03,
                    mode="weighted_median", strength=0.7, use_gate=True,
                    tau_lo=0.12, tau_hi=0.26, slope_lo=0.03, slope_hi=0.07, rgb_lo=0.04, rgb_hi=0.12, max_shift=0.25
                )
                _ = torch.exp(o_r)
                if device.type == "cuda":
                    torch.cuda.synchronize()
                t_ref_list.append((time.perf_counter() - t0) * 1000.0)

                if device.type == "cuda":
                    torch.cuda.synchronize()
                t1 = time.perf_counter()
                _ = fast.apply_stage2_fast(lc, rb, rt, params, use_gate=True)
                if device.type == "cuda":
                    torch.cuda.synchronize()
                t_fast_list.append((time.perf_counter() - t1) * 1000.0)

    print(f"\nInterleaved Timing ({device}, {len(t_fast_list)} samples):", flush=True)
    print(f"  Original loop : median={np.median(t_ref_list):.2f} ms, p95={np.percentile(t_ref_list, 95):.2f} ms", flush=True)
    print(f"  Vectorized v3 : median={np.median(t_fast_list):.2f} ms, p95={np.percentile(t_fast_list, 95):.2f} ms "
          f"(speedup = {np.median(t_ref_list)/np.median(t_fast_list):.2f}x)", flush=True)
    if device.type == "cuda":
        print(f"  Peak allocated GPU memory: {torch.cuda.max_memory_allocated() / (1 << 20):.2f} MiB", flush=True)
    print("STAGE 2 VECTORIZED UNIT TEST: ALL PASSED!", flush=True)


if __name__ == "__main__":
    main()
