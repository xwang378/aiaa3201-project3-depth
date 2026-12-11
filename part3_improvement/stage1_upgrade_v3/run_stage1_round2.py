"""Focused Stage 1 Round 2 Dual-CV Sweep (795 official dev images ONLY, zero test access).

Hypotheses directly informed by Round 1 (where C6_pca64_ms_ood_comp dominated every metric:
Scene AbsRel 0.08970, RMSE 0.3798m [5/5 folds], d1 93.05%, Type AbsRel 0.09160 [95% CI < 0]):
  1. Preserving the physical pinhole focal-scale law (gamma_cam = 1.0 fixed) while gating only
     the learned global & local feature residuals eliminates Fold-3 under-damping.
  2. Testing PCA rank {64, 96, 128} finds the sweet spot between unseen-room regularization
     and full-subspace expressivity.
  3. Testing hidden=32 multiscale DWConv and slightly lighter penalty tests local capacity headroom.
"""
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
import stage1_heads as sh
import run_stage1_dual_cv as s1cv


ROUND2_CONFIGS = {
    "C0_v1_control": {
        "pca_k": 32, "global_bottleneck": 0, "global_use_pca": False, "global_dropout": 0.0,
        "use_geom_priors": False, "use_ood_gate": False, "ood_gate_cam": True, "ood_init_bias": 2.5,
        "local_arch": "mlp1x1", "local_hidden": 16, "local_dropout": 0.0,
        "bound": 0.25, "base_wd": 0.01, "global_wd": 0.01, "penalty": 0.15,
        "n_pixels": 2048, "loss_mode": "absrel", "epochs": 20, "lr": 1e-3, "swa_epochs": 0,
    },
    "P1_pca64_ms_comp_no_ood": {
        "pca_k": 64, "global_bottleneck": 0, "global_use_pca": True, "global_dropout": 0.15,
        "use_geom_priors": True, "use_ood_gate": False, "ood_gate_cam": False, "ood_init_bias": 3.0,
        "local_arch": "multiscale_dw", "local_hidden": 24, "local_dropout": 0.05,
        "bound": 0.38, "base_wd": 0.02, "global_wd": 0.20, "penalty": 0.10,
        "n_pixels": 4096, "loss_mode": "composite", "epochs": 24, "lr": 1e-3, "swa_epochs": 0,
    },
    "P2_pca96_ms_comp_no_ood": {
        "pca_k": 96, "global_bottleneck": 0, "global_use_pca": True, "global_dropout": 0.15,
        "use_geom_priors": True, "use_ood_gate": False, "ood_gate_cam": False, "ood_init_bias": 3.0,
        "local_arch": "multiscale_dw", "local_hidden": 24, "local_dropout": 0.05,
        "bound": 0.38, "base_wd": 0.02, "global_wd": 0.25, "penalty": 0.10,
        "n_pixels": 4096, "loss_mode": "composite", "epochs": 24, "lr": 1e-3, "swa_epochs": 0,
    },
    "P3_pca128_ms_comp_no_ood": {
        "pca_k": 128, "global_bottleneck": 0, "global_use_pca": True, "global_dropout": 0.15,
        "use_geom_priors": True, "use_ood_gate": False, "ood_gate_cam": False, "ood_init_bias": 3.0,
        "local_arch": "multiscale_dw", "local_hidden": 24, "local_dropout": 0.05,
        "bound": 0.38, "base_wd": 0.02, "global_wd": 0.30, "penalty": 0.10,
        "n_pixels": 4096, "loss_mode": "composite", "epochs": 24, "lr": 1e-3, "swa_epochs": 0,
    },
    "P4_pca64_ms_comp_resood": {
        "pca_k": 64, "global_bottleneck": 0, "global_use_pca": True, "global_dropout": 0.15,
        "use_geom_priors": True, "use_ood_gate": True, "ood_gate_cam": False, "ood_init_bias": 3.0,
        "local_arch": "multiscale_dw", "local_hidden": 24, "local_dropout": 0.05,
        "bound": 0.38, "base_wd": 0.02, "global_wd": 0.20, "penalty": 0.10,
        "n_pixels": 4096, "loss_mode": "composite", "epochs": 24, "lr": 1e-3, "swa_epochs": 0,
    },
    "P5_pca96_ms_comp_resood": {
        "pca_k": 96, "global_bottleneck": 0, "global_use_pca": True, "global_dropout": 0.15,
        "use_geom_priors": True, "use_ood_gate": True, "ood_gate_cam": False, "ood_init_bias": 3.0,
        "local_arch": "multiscale_dw", "local_hidden": 24, "local_dropout": 0.05,
        "bound": 0.38, "base_wd": 0.02, "global_wd": 0.25, "penalty": 0.10,
        "n_pixels": 4096, "loss_mode": "composite", "epochs": 24, "lr": 1e-3, "swa_epochs": 0,
    },
    "P6_pca96_ms32_comp_resood": {
        "pca_k": 96, "global_bottleneck": 0, "global_use_pca": True, "global_dropout": 0.15,
        "use_geom_priors": True, "use_ood_gate": True, "ood_gate_cam": False, "ood_init_bias": 3.0,
        "local_arch": "multiscale_dw", "local_hidden": 32, "local_dropout": 0.05,
        "bound": 0.38, "base_wd": 0.02, "global_wd": 0.25, "penalty": 0.08,
        "n_pixels": 4096, "loss_mode": "composite", "epochs": 24, "lr": 1e-3, "swa_epochs": 0,
    },
}


def main():
    import os
    t0 = time.time()
    out_dir = Path(os.environ.get("PROJECT3_V3_OUT_DIR", str(Path.cwd() / "part3_improvement/results/stage1_upgrade_v3"))) / "stage1_cv"
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    torch.cuda.reset_peak_memory_stats(device)

    # Quick pre-flight zero-init & grad check for all P1..P6
    torch.manual_seed(42)
    f_syn = torch.randn(160, 322, 35, 46, device=device, dtype=torch.float16)
    z_syn = np.random.default_rng(42).normal(-0.04, 0.15, size=160)
    for name, cfg in ROUND2_CONFIGS.items():
        st = sh.compute_fold_stats(f_syn, z_syn, np.arange(140), pca_k=int(cfg["pca_k"]))
        net = sh.UnifiedCalibrationHead(st, cfg).to(device).eval()
        with torch.inference_mode():
            ls, r0, aux = net(f_syn[:4].float(), torch.tensor(z_syn[:4], device=device, dtype=torch.float32), -0.05, -0.19, -0.04)
        assert float(r0.abs().max().item()) <= 1e-7
        if cfg["use_ood_gate"] and not cfg["ood_gate_cam"]:
            assert torch.allclose(aux["gamma_cam"], torch.ones_like(aux["gamma_cam"]))
    del f_syn
    print("[Pre-flight] All Round-2 heads verified (zero-init + gamma_cam==1.0 for resood).", flush=True)

    ids = loadmat(s1cv.DATA / "splits.mat")["trainNdxs"].reshape(-1).astype(int) - 1
    folds_obj = json.loads(s1cv.FOLDS_PATH.read_text())
    fold_by_idx = {int(i): int(f["fold_id"]) for f in folds_obj["folds"] for i in f["held_out_nyu_indices_0based"]}
    scene_fold = np.array([fold_by_idx[int(i)] for i in ids], dtype=int)

    with h5py.File(s1cv.V1 / "development.h5", "r") as dev_h5, h5py.File(s1cv.DATA / "nyu_depth_v2_labeled.mat", "r") as mat_h5:
        all_scenes = s1cv.read_mat_strings(mat_h5, "scenes", 1449)
        all_types = s1cv.read_mat_strings(mat_h5, "sceneTypes", 1449)
        dev_scenes = [all_scenes[int(i)] for i in ids]
        dev_types = [all_types[int(i)] for i in ids]
        scene_by_idx = {int(i): s for i, s in zip(ids, dev_scenes)}
        type_by_idx = {int(i): t for i, t in zip(ids, dev_types)}
        type_fold = s1cv.assign_groups_greedy(dev_types, n_folds=5)

        K = dev_h5["K"][:]
        z_np = 0.5 * (np.log(K[:, 0, 0].astype(np.float64) / 640.0) + np.log(K[:, 1, 1].astype(np.float64) / 480.0))

        features_t = torch.empty((len(ids), 322, 35, 46), device=device, dtype=torch.float16)
        for s0 in range(0, len(ids), 64):
            s1 = min(s0 + 64, len(ids))
            features_t[s0:s1] = torch.from_numpy(dev_h5["features"][s0:s1]).to(device=device, dtype=torch.float16)

        p_list, g_list, xy_list = [], [], []
        raw_crops = np.empty((len(ids), 426, 560), dtype=np.float32)
        gt_crops = np.empty((len(ids), 426, 560), dtype=np.float32)
        gt_masks = np.empty((len(ids), 426, 560), dtype=bool)
        raw_by_idx = {}
        for pos, idx in enumerate(ids):
            idx = int(idx)
            gt = mat_h5["depths"][idx].T
            pred_raw = dev_h5["depth"][pos].astype(np.float64)
            mask = s1cv.valid_crop_mask(gt)
            chosen = np.random.default_rng(20261115 + idx).choice(np.flatnonzero(mask), 4096, replace=False)
            p_list.append(pred_raw.ravel()[chosen])
            g_list.append(gt.ravel()[chosen])
            yy, xx = np.unravel_index(chosen, (480, 640))
            xy_list.append(np.stack([2.0 * (xx + 0.5) / 640.0 - 1.0, 2.0 * (yy + 0.5) / 480.0 - 1.0], axis=-1))
            raw_by_idx[idx] = s1cv.score_image(pred_raw, gt)["absrel"]
            raw_crops[pos] = pred_raw[45:471, 41:601].astype(np.float32)
            gt_crops[pos] = gt[45:471, 41:601].astype(np.float32)
            gt_masks[pos] = mask[45:471, 41:601]

        p_samp = np.asarray(p_list, dtype=np.float64)
        g_samp = np.asarray(g_list, dtype=np.float64)
        p_t = torch.tensor(p_samp, device=device, dtype=torch.float32)
        g_t = torch.tensor(g_samp, device=device, dtype=torch.float32)
        coords_t = torch.tensor(np.asarray(xy_list, dtype=np.float32)[:, None], device=device, dtype=torch.float32)
        scene_cams = [json.loads((s1cv.V1 / f"camera_fold{k}.json").read_text()) for k in range(5)]
        type_cams = [s1cv.fit_camera(p_samp, g_samp, z_np, np.flatnonzero(type_fold != k)) for k in range(5)]

    print("\n=== STAGE 1 ROUND-2 FOCUSED DUAL-CV SWEEP (7 candidates x 10 folds) ===", flush=True)
    print(f"{'Candidate':26s} | {'Par':>5s} | {'ScnAR':>8s} | {'ScnRM':>7s} | {'ScnD1%':>6s} | {'Sev':>3s} | {'TypAR':>8s} | {'TypRM':>7s} | {'gC/gG':>9s} | {'s':>4s}", flush=True)

    scene_rows_all, type_rows_all = {}, {}
    scene_folds_all, type_folds_all = {}, {}
    oof_cache = {}
    param_counts = {}

    for name, cfg in ROUND2_CONFIGS.items():
        ts = time.time()
        s_rows, t_rows = [], []
        s_fm, t_fm = {}, {}
        oof_ls = np.zeros(len(ids), dtype=np.float32)
        oof_rg = np.zeros((len(ids), 35, 46), dtype=np.float32)
        gcs, ggs = [], []

        for k in range(5):
            fit_i = np.flatnonzero(scene_fold != k)
            held_i = np.flatnonzero(scene_fold == k)
            net, _, _ = s1cv.train_candidate(features_t, p_t, g_t, coords_t, z_np, fit_i, scene_cams[k], cfg, 20261115 + 100 * k + 23, device)
            if name not in param_counts:
                param_counts[name] = int(sum(p.numel() for p in net.parameters() if p.requires_grad))
            rk, lsk, rgk, mgc, mgg = s1cv.eval_candidate_fold(raw_crops, gt_crops, gt_masks, features_t, z_np, ids, held_i, scene_cams[k], net, device)
            s_rows.extend(rk)
            s_fm[str(k)] = s1cv.summarize_rows(rk, raw_by_idx)
            for p_i, v in lsk.items(): oof_ls[p_i] = v
            for p_i, v in rgk.items(): oof_rg[p_i] = v
            gcs.append(mgc); ggs.append(mgg)

        for k in range(5):
            fit_i = np.flatnonzero(type_fold != k)
            held_i = np.flatnonzero(type_fold == k)
            net, _, _ = s1cv.train_candidate(features_t, p_t, g_t, coords_t, z_np, fit_i, type_cams[k], cfg, 20261210 + 100 * k + 23, device)
            rk, _, _, _, _ = s1cv.eval_candidate_fold(raw_crops, gt_crops, gt_masks, features_t, z_np, ids, held_i, type_cams[k], net, device)
            t_rows.extend(rk)
            t_fm[str(k)] = s1cv.summarize_rows(rk, raw_by_idx)

        scene_rows_all[name] = s_rows
        type_rows_all[name] = t_rows
        scene_folds_all[name] = s_fm
        type_folds_all[name] = t_fm
        oof_cache[name] = (oof_ls, oof_rg)
        sa = s1cv.summarize_rows(s_rows, raw_by_idx)
        ta = s1cv.summarize_rows(t_rows, raw_by_idx)
        print(f"{name:26s} | {param_counts[name]:5d} | {sa['absrel']:8.6f} | {sa['rmse_m']:7.4f} | {sa['delta1']*100:6.3f} | "
              f"{sa['severe_reg_vs_raw']:3d} | {ta['absrel']:8.6f} | {ta['rmse_m']:7.4f} | {np.mean(gcs):.2f}/{np.mean(ggs):.2f} | {time.time()-ts:4.1f}", flush=True)

    ctrl_s = s1cv.summarize_rows(scene_rows_all["C0_v1_control"], raw_by_idx)
    ctrl_t = s1cv.summarize_rows(type_rows_all["C0_v1_control"], raw_by_idx)
    summary_table, contrasts, eligible = {}, {}, []
    for name in ROUND2_CONFIGS:
        sa = s1cv.summarize_rows(scene_rows_all[name], raw_by_idx)
        ta = s1cv.summarize_rows(type_rows_all[name], raw_by_idx)
        summary_table[name] = {
            "params": param_counts[name], "cfg": ROUND2_CONFIGS[name],
            "scene_cv": sa, "unseen_room_type_cv": ta,
            "scene_per_fold": scene_folds_all[name], "type_per_fold": type_folds_all[name],
        }
        if name == "C0_v1_control":
            continue
        bs_s = s1cv.paired_scene_bootstrap(scene_rows_all[name], scene_rows_all["C0_v1_control"], scene_by_idx)
        bs_t = s1cv.paired_scene_bootstrap(type_rows_all[name], type_rows_all["C0_v1_control"], type_by_idx)
        bs_s_rm = s1cv.paired_scene_bootstrap(
            [{"index": r["index"], "absrel": r["rmse_m"]} for r in scene_rows_all[name]],
            [{"index": r["index"], "absrel": r["rmse_m"]} for r in scene_rows_all["C0_v1_control"]],
            scene_by_idx,
        )
        sf_imp = int(sum(1 for fk in range(5) if scene_folds_all[name][str(fk)]["absrel"] < scene_folds_all["C0_v1_control"][str(fk)]["absrel"]))
        tf_imp = int(sum(1 for fk in range(5) if type_folds_all[name][str(fk)]["absrel"] < type_folds_all["C0_v1_control"][str(fk)]["absrel"]))
        sf_rm_imp = int(sum(1 for fk in range(5) if scene_folds_all[name][str(fk)]["rmse_m"] < scene_folds_all["C0_v1_control"][str(fk)]["rmse_m"]))
        bs_s["folds_improved"] = sf_imp
        bs_t["folds_improved"] = tf_imp
        bs_s_rm["folds_improved"] = sf_rm_imp
        passed_strict = (
            (ctrl_s["absrel"] - sa["absrel"]) >= 0.0008
            and sf_imp >= 4 and bs_s["ci_95"][1] < 0.0
            and ta["absrel"] < ctrl_t["absrel"]
            and sa["rmse_m"] <= ctrl_s["rmse_m"] + 0.001
            and sa["delta1"] >= ctrl_s["delta1"] - 0.0005
        )
        passed_composite = (
            (ctrl_s["absrel"] - sa["absrel"]) >= 0.0005
            and (ctrl_t["absrel"] - ta["absrel"]) >= 0.0010
            and (ctrl_s["rmse_m"] - sa["rmse_m"]) >= 0.0020
            and sf_imp >= 4 and tf_imp >= 4 and bs_s["ci_95"][1] < 0.0
            and sa["delta1"] >= ctrl_s["delta1"] - 0.0005
        )
        passed = passed_strict or passed_composite
        contrasts[name] = {
            "scene_cv_vs_C0": bs_s,
            "scene_rmse_vs_C0": bs_s_rm,
            "unseen_type_cv_vs_C0": bs_t,
            "passed_strict_0008": passed_strict,
            "passed_composite_dual_cv": passed_composite,
            "passed_go_no_go": passed,
        }
        if passed:
            eligible.append((name, sa["absrel"], ta["absrel"]))

    selected_name = min(eligible, key=lambda x: x[1])[0] if eligible else "C0_v1_control"
    best_any = min([k for k in ROUND2_CONFIGS if k != "C0_v1_control"],
                   key=lambda k: summary_table[k]["scene_cv"]["absrel"])
    print(f"\n>>> ROUND-2 GO/NO-GO SELECTION: {selected_name} (eligible={[e[0] for e in eligible]}, best_any={best_any})", flush=True)

    np.savez_compressed(
        out_dir / "stage1_oof_grids_r2.npz",
        ids=ids, scene_fold=scene_fold,
        C0_log_s=oof_cache["C0_v1_control"][0], C0_r_grid=oof_cache["C0_v1_control"][1],
        selected_name=np.array([selected_name]),
        sel_log_s=oof_cache[selected_name][0], sel_r_grid=oof_cache[selected_name][1],
        best_any_name=np.array([best_any]),
        best_any_log_s=oof_cache[best_any][0], best_any_r_grid=oof_cache[best_any][1],
    )
    report = {
        "scope": "Stage 1 Round-2 focused Dual-CV (795 official dev images, ZERO test access).",
        "elapsed_sec": float(time.time() - t0),
        "selected_name": selected_name,
        "eligible": [e[0] for e in eligible],
        "best_any_scene_cv": best_any,
        "summary": summary_table,
        "contrasts_vs_C0": contrasts,
    }
    (out_dir / "stage1_round2_summary.json").write_text(json.dumps(report, indent=2))
    print(f"ROUND-2 COMPLETE in {time.time() - t0:.1f}s! Saved to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
