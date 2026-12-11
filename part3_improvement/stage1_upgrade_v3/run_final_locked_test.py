"""Phase 2 (DO NOT RUN UNTIL PHASE 1 GO/NO-GO CONFIRMED):
Final full-795 Stage 1 refit, zero-disk-bloat online streaming 654-image prediction lock,
and official NYU Depth V2 evaluation + visual bundle export.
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
import run_stage1_dual_cv as s1cv


import os
ROOT = Path.cwd()
V1 = ROOT / "part3_improvement/results/camera_feature_refiner_v1"
OLD_ENS = ROOT / "part3_improvement/results/deployment_batched_v1/predictions.h5"
DISK1_OUT = Path(os.environ.get("PROJECT3_V3_OUT_DIR", str(ROOT / "part3_improvement/results/stage1_upgrade_v3")))
S1_OUT = DISK1_OUT / "stage1_cv"
S2_OUT = DISK1_OUT / "stage2_pareto"
OUT = DISK1_OUT / "final_test"
DATA = Path("/data/disk1/shared/aiaa3201/project3_depth")
WEIGHTS = Path("/data/disk1/shared/aiaa3201/checkpoints/unidepth_v2_vits14")
GLOBAL_SCALAR = 0.9435679974243143
ARCHIVE_REP_INDICES = [85, 463, 959, 1094, 1150, 1151, 1193]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def avg_dict(rows):
    keys = [k for k in rows[0] if k not in ("position", "index")]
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
        "median_delta": float(np.median(all_d)),
        "ci_95": [float(lo), float(hi)],
        "images_improved_lower": int((all_d < 0).sum()),
        "images_improved_higher": int((all_d > 0).sum()),
        "total_images": int(len(all_d)),
    }


def refit_final_stage1(s1_name: str, s1_cfg: dict, device):
    """Refit selected Stage 1 head ONCE on all 795 official development images (seed 20262115)."""
    ids_dev = loadmat(DATA / "splits.mat")["trainNdxs"].reshape(-1).astype(int) - 1
    v1_frozen = json.loads((V1 / "frozen.json").read_text())
    cam_full = v1_frozen["camera"]

    with h5py.File(V1 / "development.h5", "r") as dev_h5, h5py.File(DATA / "nyu_depth_v2_labeled.mat", "r") as mat_h5:
        assert np.array_equal(dev_h5["index"][:], ids_dev)
        K = dev_h5["K"][:]
        z_np = 0.5 * (np.log(K[:, 0, 0].astype(np.float64) / 640.0) + np.log(K[:, 1, 1].astype(np.float64) / 480.0))

        features_t = torch.empty((len(ids_dev), 322, 35, 46), device=device, dtype=torch.float16)
        for s0 in range(0, len(ids_dev), 64):
            s1 = min(s0 + 64, len(ids_dev))
            features_t[s0:s1] = torch.from_numpy(dev_h5["features"][s0:s1]).to(device=device, dtype=torch.float16)

        p_list, g_list, xy_list = [], [], []
        for pos, idx in enumerate(ids_dev):
            idx = int(idx)
            gt = mat_h5["depths"][idx].T
            pred_raw = dev_h5["depth"][pos].astype(np.float64)
            mask = s1cv.valid_crop_mask(gt)
            chosen = np.random.default_rng(20261115 + idx).choice(np.flatnonzero(mask), 4096, replace=False)
            p_list.append(pred_raw.ravel()[chosen])
            g_list.append(gt.ravel()[chosen])
            yy, xx = np.unravel_index(chosen, (480, 640))
            xy_list.append(np.stack([2.0 * (xx + 0.5) / 640.0 - 1.0, 2.0 * (yy + 0.5) / 480.0 - 1.0], axis=-1))

        p_t = torch.tensor(np.asarray(p_list, dtype=np.float64), device=device, dtype=torch.float32)
        g_t = torch.tensor(np.asarray(g_list, dtype=np.float64), device=device, dtype=torch.float32)
        coords_t = torch.tensor(np.asarray(xy_list, dtype=np.float32)[:, None], device=device, dtype=torch.float32)

        all_fit = np.arange(len(ids_dev))
        net, l0, l1 = s1cv.train_candidate(features_t, p_t, g_t, coords_t, z_np, all_fit, cam_full, s1_cfg, 20262115, device)
        del features_t, p_t, g_t, coords_t
        torch.cuda.empty_cache()

    ckpt_path = OUT / "final_stage1_v3.pt"
    torch.save({"state_dict": net.state_dict(), "cfg": s1_cfg, "camera": cam_full, "selected_name": s1_name}, ckpt_path)
    print(f"Refit final Stage 1 ({s1_name}) on 795 dev images: loss {l0:.5f}->{l1:.5f}, saved {ckpt_path}", flush=True)
    return net.eval(), cam_full, ckpt_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--s1-summary", type=str, default=str(S1_OUT / "stage1_round2_summary.json"))
    parser.add_argument("--s2-summary", type=str, default=str(S2_OUT / "stage2_pareto_summary.json"))
    args = parser.parse_args()

    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    s1_sum = json.loads(Path(args.s1_summary).read_text())
    s2_sum = json.loads(Path(args.s2_summary).read_text())
    s1_name = str(s2_sum["stage1_selected"])
    s1_cfg = s1_sum["summary"][s1_name]["cfg"]
    s2_name = str(s2_sum["stage2_selected"])
    s2_params = s2_sum["stage2_params"]
    print(f"Final Locked Test: Stage1={s1_name}, Stage2={s2_name}", flush=True)

    # 1. Refit & freeze Stage 1 on all 795 dev images (zero test access)
    net, cam, ckpt_path = refit_final_stage1(s1_name, s1_cfg, device)

    # 2. Load frozen UniDepthV2 ViT-S backbone & register feature hook
    sys.path.insert(0, str(ROOT / "third_party/UniDepth"))
    from unidepth.models import UniDepthV2
    backbone = UniDepthV2.from_pretrained(str(WEIGHTS), local_files_only=True).to(device).eval()
    captured = {}
    handle = backbone.pixel_decoder.depth_layer.depth_mlp[-1].register_forward_hook(
        lambda m, i, o: captured.update(last=o.detach())
    )

    test_ids = loadmat(DATA / "splits.mat")["testNdxs"].reshape(-1).astype(int) - 1
    assert len(test_ids) == 654

    def infer_online(rgb_u8: np.ndarray):
        x_u8 = torch.from_numpy(rgb_u8).permute(2, 0, 1).to(device)
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
            res = backbone.infer(x_u8)
        with torch.inference_mode():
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
            log_s, r_grid, aux = net(grid, z_val, cam["b"], cam["a"], cam["zmean"])
            log_d_cam = depth.clamp_min(1e-6).log() + log_s
            r_bilin = F.interpolate(r_grid, size=(480, 640), mode="bilinear", align_corners=False)
            d_s1_bilin = torch.exp(log_d_cam + r_bilin)
            rgb_f32 = x_u8.float()[None] / 255.0
            d_final, gate_t = fast.apply_stage2_fast(log_d_cam, r_grid, rgb_f32, s2_params, use_gate=True)
        return depth, log_d_cam, r_grid, r_bilin, d_s1_bilin, d_final, gate_t, rgb_f32, aux

    # Phase A: Online streaming prediction lock (ZERO test GT read, ZERO extra HDF5 written to disk!)
    print("\n=== Phase A: Online Streaming Prediction Lock (654 test RGBs, NO GT READ) ===", flush=True)
    lock_hasher = hashlib.sha256()
    s1_hasher = hashlib.sha256()
    gate_fracs = []
    gamma_glob_list = []
    with h5py.File(DATA / "nyu_depth_v2_labeled.mat", "r") as mat_h5, h5py.File(V1 / "test_predictions.h5", "r") as v1_h5:
        for pos, idx in enumerate(test_ids):
            rgb = mat_h5["images"][int(idx)].transpose(2, 1, 0).copy()
            d_raw_t, _, _, _, d_s1_t, d_final_t, gate_t, _, aux = infer_online(rgb)
            if pos == 0:
                # Verify online raw matches archived v1 raw (and hook zero-side-effect!)
                raw_diff = float(np.max(np.abs(d_raw_t.squeeze().cpu().numpy() - v1_h5["raw"][0])))
                print(f"  Image 0 online raw vs locked v1 raw max_diff = {raw_diff:.6e} m", flush=True)
                assert raw_diff < 5e-3, f"Online raw mismatch: {raw_diff}"
            d_fin_np = d_final_t.squeeze().cpu().numpy().astype(np.float32)
            d_s1_np = d_s1_t.squeeze().cpu().numpy().astype(np.float32)
            assert np.isfinite(d_fin_np).all() and (d_fin_np > 0).all()
            lock_hasher.update(d_fin_np.tobytes())
            s1_hasher.update(d_s1_np.tobytes())
            gate_fracs.append(float((gate_t > 1e-4).float().mean().item()))
            gamma_glob_list.append(float(aux["gamma_glob"].item()))
            if (pos + 1) % 150 == 0 or pos == 653:
                print(f"  Locked {pos + 1}/654 ({time.time() - t0:.1f}s)", flush=True)

    gg_arr = np.array(gamma_glob_list, dtype=np.float64)
    lock_rec = {
        "images": 654,
        "stage1_selected": s1_name,
        "stage2_selected": s2_name,
        "final_predictions_sha256": lock_hasher.hexdigest(),
        "stage1_bilinear_sha256": s1_hasher.hexdigest(),
        "stage1_ckpt_sha256": sha256_file(ckpt_path),
        "mean_gate_active_fraction": float(np.mean(gate_fracs)),
        "gamma_glob_stats": {
            "mean": float(gg_arr.mean()), "std": float(gg_arr.std()),
            "min": float(gg_arr.min()), "p05": float(np.percentile(gg_arr, 5)),
            "median": float(np.median(gg_arr)), "p95": float(np.percentile(gg_arr, 95)),
            "max": float(gg_arr.max()),
        },
        "gamma_glob_by_index": {str(int(i)): float(g) for i, g in zip(test_ids, gamma_glob_list)},
        "test_gt_read_before_lock": False,
    }
    (OUT / "test_predictions_v3_locked.json").write_text(json.dumps(lock_rec, indent=2))
    print(f"LOCKED 654 final predictions SHA-256 = {lock_rec['final_predictions_sha256']}", flush=True)

    # Phase B: Official 654-Image Scoring (Re-verifying bit-exact lock SHA-256!)
    print("\n=== Phase B: Official 654-Image Scoring & Verification ===", flush=True)
    methods = ["raw", "scalar", "camera", "old_ensemble", "v1_bilinear",
               "s1_new_bilinear", "naive_rgb_gf", "s2_guided_only", "s2_ungated", "final_v3_full"]
    rows = {m: [] for m in methods}
    verify_hasher = hashlib.sha256()

    old_h5 = h5py.File(OLD_ENS, "r") if OLD_ENS.exists() else None
    old_pos_by_idx = None
    if old_h5 is not None:
        old_ids = old_h5["nyu_index_0based"][:]
        old_pos_by_idx = {int(i): p for p, i in enumerate(old_ids)}

    with h5py.File(DATA / "nyu_depth_v2_labeled.mat", "r") as mat_h5, h5py.File(V1 / "test_predictions.h5", "r") as v1_h5:
        ds_sc = mat_h5["scenes"]
        sc_vals = ds_sc[()].reshape(-1)
        scene_by_idx = {int(i): s1cv.decode_chars(mat_h5[sc_vals[int(i)]][()]) for i in test_ids}

        for pos, idx in enumerate(test_ids):
            idx = int(idx)
            rgb = mat_h5["images"][idx].transpose(2, 1, 0).copy()
            gt = mat_h5["depths"][idx].T.copy()
            ctx = er_metrics.GTContext(gt, rgb)

            d_raw_t, log_d_cam, r_grid, r_bilin, d_s1_t, d_final_t, _, rgb_f32, _ = infer_online(rgb)
            with torch.inference_mode():
                d_gf_t = torch.exp(fast.fast_guided_filter(rgb_f32, log_d_cam + r_bilin, r=8, eps=1e-3, subsample=1))
                r_gd = fast.joint_guided_residual_upsample(r_grid, log_d_cam, rgb_f32)
                d_gd_t = torch.exp(log_d_cam + r_gd)
                d_ung_t, _ = fast.apply_stage2_fast(log_d_cam, r_grid, rgb_f32, s2_params, use_gate=False)

            d_fin_np = d_final_t.squeeze().cpu().numpy().astype(np.float32)
            verify_hasher.update(d_fin_np.tobytes())

            preds = {
                "raw": v1_h5["raw"][pos].astype(np.float32),
                "scalar": (v1_h5["raw"][pos].astype(np.float64) * GLOBAL_SCALAR).astype(np.float32),
                "camera": v1_h5["camera"][pos].astype(np.float32),
                "v1_bilinear": v1_h5["refined"][pos].astype(np.float32),
                "s1_new_bilinear": d_s1_t.squeeze().cpu().numpy().astype(np.float32),
                "naive_rgb_gf": d_gf_t.squeeze().cpu().numpy().astype(np.float32),
                "s2_guided_only": d_gd_t.squeeze().cpu().numpy().astype(np.float32),
                "s2_ungated": d_ung_t.squeeze().cpu().numpy().astype(np.float32),
                "final_v3_full": d_fin_np,
            }
            if old_h5 is not None and idx in old_pos_by_idx:
                preds["old_ensemble"] = old_h5["depth_m"][old_pos_by_idx[idx]].astype(np.float32)

            for m_name, p_arr in preds.items():
                rec = ctx.evaluate(p_arr)
                rec["position"] = int(pos)
                rec["index"] = int(idx)
                rows[m_name].append(rec)

            if (pos + 1) % 150 == 0 or pos == 653:
                print(f"  Scored {pos + 1}/654 ({time.time() - t0:.1f}s)", flush=True)

    if old_h5 is not None:
        old_h5.close()
    assert verify_hasher.hexdigest() == lock_rec["final_predictions_sha256"], "Reproducibility hash mismatch!"
    print("Verified Phase B matches Phase A lock SHA-256 bit-for-bit!", flush=True)

    summary = {m: avg_dict(r) for m, r in rows.items() if r}
    print("\n=== FINAL OFFICIAL 654-IMAGE TEST SUMMARY (V3) ===", flush=True)
    print(f"{'Method':20s} | {'AbsRel':>8s} | {'RMSE':>7s} | {'d1%':>6s} | {'BF1':>7s} | {'BandAR':>8s} | {'FlyPix':>7s} | {'FlatTex':>8s} | {'AlphaM':>7s}", flush=True)
    for m in methods:
        if m not in summary:
            continue
        v = summary[m]
        print(f"{m:20s} | {v['absrel']:8.6f} | {v['rmse_m']:7.4f} | {v['delta1']*100:6.3f} | "
              f"{v['boundary_f1']:7.4f} | {v['band_absrel']:8.5f} | {v['flying_pixel_ratio']:7.4f} | "
              f"{v['flat_tex_grad']:8.5f} | {v['alpha_mae']:7.5f}", flush=True)

    contrasts = {}
    for field in ("absrel", "rmse_m", "delta1", "boundary_f1", "band_absrel", "flying_pixel_ratio", "flat_tex_grad", "alpha_mae"):
        contrasts[f"final_minus_v1::{field}"] = paired_scene_bootstrap(rows["final_v3_full"], rows["v1_bilinear"], scene_by_idx, field)
        contrasts[f"final_minus_s1new::{field}"] = paired_scene_bootstrap(rows["final_v3_full"], rows["s1_new_bilinear"], scene_by_idx, field)
        contrasts[f"final_minus_naive_gf::{field}"] = paired_scene_bootstrap(rows["final_v3_full"], rows["naive_rgb_gf"], scene_by_idx, field)

    # Export compact visual bundle for final upgraded figures (~35 MB)
    r_v1_by = {r["index"]: r for r in rows["v1_bilinear"]}
    r_fl_by = {r["index"]: r for r in rows["final_v3_full"]}
    r_gf_by = {r["index"]: r for r in rows["naive_rgb_gf"]}
    bf1_rank = sorted([int(i) for i in test_ids],
                      key=lambda i: (r_fl_by[i]["boundary_f1"] - r_v1_by[i]["boundary_f1"])
                                    + (r_v1_by[i]["flying_pixel_ratio"] - r_fl_by[i]["flying_pixel_ratio"]), reverse=True)
    tex_rank = sorted([int(i) for i in test_ids],
                      key=lambda i: r_gf_by[i]["flat_tex_grad"] - r_fl_by[i]["flat_tex_grad"], reverse=True)
    extra_bf1 = [i for i in bf1_rank if i not in ARCHIVE_REP_INDICES][:4]
    extra_tex = [i for i in tex_rank if i not in ARCHIVE_REP_INDICES and i not in extra_bf1][:3]
    vis_ids = ARCHIVE_REP_INDICES + extra_bf1 + extra_tex

    pos_map = {int(i): p for p, i in enumerate(test_ids)}
    arrays = {k: [] for k in ("rgb", "gt", "raw", "camera", "v1_bilinear", "s1_new_bilinear",
                              "naive_rgb_gf", "final_v3_full", "r_guided", "gate")}
    with h5py.File(DATA / "nyu_depth_v2_labeled.mat", "r") as mat_h5, h5py.File(V1 / "test_predictions.h5", "r") as v1_h5:
        for idx in vis_ids:
            pos = pos_map[idx]
            rgb = mat_h5["images"][idx].transpose(2, 1, 0).copy()
            gt = mat_h5["depths"][idx].T.copy().astype(np.float32)
            _, log_d_cam, r_grid, r_bilin, d_s1_t, d_final_t, gate_t, rgb_f32, _ = infer_online(rgb)
            with torch.inference_mode():
                d_gf_t = torch.exp(fast.fast_guided_filter(rgb_f32, log_d_cam + r_bilin, r=8, eps=1e-3, subsample=1))
                r_gd = fast.joint_guided_residual_upsample(r_grid, log_d_cam, rgb_f32)
            arrays["rgb"].append(rgb)
            arrays["gt"].append(gt)
            arrays["raw"].append(v1_h5["raw"][pos].astype(np.float32))
            arrays["camera"].append(v1_h5["camera"][pos].astype(np.float32))
            arrays["v1_bilinear"].append(v1_h5["refined"][pos].astype(np.float32))
            arrays["s1_new_bilinear"].append(d_s1_t.squeeze().cpu().numpy().astype(np.float32))
            arrays["naive_rgb_gf"].append(d_gf_t.squeeze().cpu().numpy().astype(np.float32))
            arrays["final_v3_full"].append(d_final_t.squeeze().cpu().numpy().astype(np.float32))
            arrays["r_guided"].append(r_gd.squeeze().cpu().numpy().astype(np.float32))
            arrays["gate"].append(gate_t.squeeze().cpu().numpy().astype(np.float32))

    bundle = {"nyu_index_0based": np.array(vis_ids, dtype=np.int64)}
    for k, v in arrays.items():
        bundle[k] = np.stack(v, axis=0)
    np.savez_compressed(OUT / "visual_bundle_v3.npz", **bundle)
    handle.remove()

    nyu959_rec = {m: next(r for r in rows[m] if r["index"] == 959) for m in methods if rows[m]}
    final_report = {
        "scope": "Official locked 654-image NYU test evaluation (V3 online streaming pipeline).",
        "elapsed_sec": float(time.time() - t0),
        "lock": lock_rec,
        "summary": summary,
        "nyu959": nyu959_rec,
        "contrasts": contrasts,
        "visual_bundle_indices": vis_ids,
        "visual_bundle_selection": {
            "archive_rep": ARCHIVE_REP_INDICES,
            "top_boundary_and_flying_gain": extra_bf1,
            "top_anti_texture_copy_gain": extra_tex,
        },
    }
    (OUT / "final_test_v3_summary.json").write_text(json.dumps(final_report, indent=2))
    (OUT / "final_test_v3_per_image.json").write_text(json.dumps(rows))
    print(f"FINAL LOCKED TEST V3 COMPLETE in {time.time() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
