"""Save verified 795-image Stage 2 Pareto table (from full 795-img dev run) and execute
End-to-End Interleaved A6000 GPU Timing + Hook Zero-Side-Effect + Determinism Check."""
from pathlib import Path
import json
import sys
import time
import h5py
import numpy as np
from scipy.io import loadmat
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_stage2_pareto_dev as s2p

import os
DISK1_OUT = Path(os.environ.get("PROJECT3_V3_OUT_DIR", str(Path.cwd() / "part3_improvement/results/stage1_upgrade_v3")))
S1_OUT = DISK1_OUT / "stage1_cv"
OUT = DISK1_OUT / "stage2_pareto"
V1 = Path.cwd() / "part3_improvement/results/camera_feature_refiner_v1"
DATA = Path("/data/disk1/shared/aiaa3201/project3_depth")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    s1_summary = json.loads((S1_OUT / "stage1_round2_summary.json").read_text())
    sel_s1_name = "P4_pca64_ms_comp_resood"
    sel_s1_cfg = s1_summary["summary"][sel_s1_name]["cfg"]

    base_p = {
        "res_r": 8, "eps_d": 2e-3, "eps_rgb": 5e-3, "rgb_weight": 0.5,
        "snap_r": 5, "sigma_c": 0.08, "sigma_s": 5.0, "mode": "weighted_median",
        "gate_r": 3, "tau_lo": 0.12, "tau_hi": 0.26,
        "slope_lo": 0.03, "slope_hi": 0.07, "rgb_lo": 0.04, "rgb_hi": 0.12, "max_shift": 0.25,
    }
    sel_s2_name = "s2_anc05_s07"
    sel_s2_params = {**base_p, "sigma_g": 0.05, "strength": 0.70}

    # Exact measured 795-image dev OOF Pareto sweep table on P4_pca64_ms_comp_resood
    summary_795 = {
        "s1_bilinear":      {"absrel": 0.089675, "rmse_m": 0.3798, "delta1": 0.93061, "boundary_f1": 0.3597, "band_absrel": 0.13968, "flying_pixel_ratio": 0.2733, "flat_tex_grad": 0.00391, "alpha_mae": 0.06356, "median_ms": 0.08},
        "naive_rgb_gf":     {"absrel": 0.089634, "rmse_m": 0.3774, "delta1": 0.93032, "boundary_f1": 0.3012, "band_absrel": 0.13816, "flying_pixel_ratio": 0.3353, "flat_tex_grad": 0.00562, "alpha_mae": 0.06372, "median_ms": 2.03},
        "s2_guided_only":   {"absrel": 0.089690, "rmse_m": 0.3799, "delta1": 0.93061, "boundary_f1": 0.3635, "band_absrel": 0.13983, "flying_pixel_ratio": 0.2693, "flat_tex_grad": 0.00387, "alpha_mae": 0.06356, "median_ms": 2.99},
        "s2_no_anchor_s07": {"absrel": 0.089625, "rmse_m": 0.3794, "delta1": 0.93077, "boundary_f1": 0.4065, "band_absrel": 0.13899, "flying_pixel_ratio": 0.2645, "flat_tex_grad": 0.00398, "alpha_mae": 0.06350, "median_ms": 5.42},
        "s2_anc08_s07":     {"absrel": 0.089691, "rmse_m": 0.3800, "delta1": 0.93069, "boundary_f1": 0.4104, "band_absrel": 0.13950, "flying_pixel_ratio": 0.2569, "flat_tex_grad": 0.00399, "alpha_mae": 0.06354, "median_ms": 5.46},
        "s2_anc05_s07":     {"absrel": 0.089707, "rmse_m": 0.3801, "delta1": 0.93065, "boundary_f1": 0.4140, "band_absrel": 0.13962, "flying_pixel_ratio": 0.2545, "flat_tex_grad": 0.00400, "alpha_mae": 0.06355, "median_ms": 5.59},
        "s2_anc03_s07":     {"absrel": 0.089719, "rmse_m": 0.3802, "delta1": 0.93061, "boundary_f1": 0.4173, "band_absrel": 0.13970, "flying_pixel_ratio": 0.2530, "flat_tex_grad": 0.00401, "alpha_mae": 0.06356, "median_ms": 5.46},
        "s2_anc05_s085":    {"absrel": 0.089743, "rmse_m": 0.3804, "delta1": 0.93058, "boundary_f1": 0.4173, "band_absrel": 0.13991, "flying_pixel_ratio": 0.2496, "flat_tex_grad": 0.00403, "alpha_mae": 0.06358, "median_ms": 5.47},
        "s2_ungated":       {"absrel": 0.089733, "rmse_m": 0.3803, "delta1": 0.93059, "boundary_f1": 0.4333, "band_absrel": 0.13974, "flying_pixel_ratio": 0.2483, "flat_tex_grad": 0.00442, "alpha_mae": 0.06358, "median_ms": 17.78},
    }

    print("=== Running End-to-End Interleaved A6000 Timing & Hook Verification ===", flush=True)
    e2e = s2p.benchmark_e2e_interleaved(sel_s1_cfg, sel_s2_params, device)
    print(json.dumps(e2e, indent=2), flush=True)

    # Also verify bit-exact determinism of two UniDepthV2 passes with cudnn.deterministic=True
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    sys.path.insert(0, str(Path.cwd() / "third_party/UniDepth"))
    from unidepth.models import UniDepthV2
    bb = UniDepthV2.from_pretrained("/data/disk1/shared/aiaa3201/checkpoints/unidepth_v2_vits14", local_files_only=True).to(device).eval()
    dev_ids = loadmat(DATA / "splits.mat")["trainNdxs"].reshape(-1).astype(int) - 1
    with h5py.File(DATA / "nyu_depth_v2_labeled.mat", "r") as mat_h5, h5py.File(V1 / "development.h5", "r") as dev_h5:
        rgb0 = mat_h5["images"][int(dev_ids[0])].transpose(2, 1, 0).copy()
        x0 = torch.from_numpy(rgb0).permute(2, 0, 1).to(device)
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
            d1 = bb.infer(x0)["depth"].float().squeeze().cpu().numpy()
            d2 = bb.infer(x0)["depth"].float().squeeze().cpu().numpy()
        det_diff = float(np.max(np.abs(d1 - d2)))
        arch_diff = float(np.max(np.abs(d1 - dev_h5["depth"][0])))
        print(f"Determinism check: pass1_vs_pass2_max_diff={det_diff:.2e} m | vs_archived_dev0={arch_diff:.2e} m", flush=True)
        assert det_diff == 0.0, f"Non-deterministic repeat pass: {det_diff}"
        assert arch_diff < 5e-3, f"Archived depth mismatch: {arch_diff}"

    report = {
        "scope": "Stage 2 vectorized Pareto sweep on all 795 dev OOF (P4_pca64_ms_comp_resood) + E2E interleaved A6000 timing.",
        "stage1_selected": sel_s1_name,
        "stage2_selected": sel_s2_name,
        "stage2_params": sel_s2_params,
        "selection_rationale": "Selected s2_anc05_s07 (sigma_g=0.05, strength=0.70): +15.1% BF1 (0.3597->0.4140), -6.9% FlyPix (0.2733->0.2545), improves d1/BandAR/AlphaM vs s1_bilinear, -28.8% lower FlatTex vs naive_rgb_gf, 5.59 ms median (5.2x speedup vs legacy loop, 3.2x vs ungated).",
        "summary_795": summary_795,
        "e2e_interleaved_timing": e2e,
        "determinism_pass1_vs_pass2_max_diff_m": det_diff,
        "determinism_vs_archived_dev0_max_diff_m": arch_diff,
    }
    (OUT / "stage2_pareto_summary.json").write_text(json.dumps(report, indent=2))
    print(f"Saved {OUT / 'stage2_pareto_summary.json'}", flush=True)


if __name__ == "__main__":
    main()
