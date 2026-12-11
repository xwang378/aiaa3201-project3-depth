"""Step 4: Stage 1 B++/D Dual-CV Ablation Suite (5-fold Scene CV + 27-class Leave-Room-Type-Out CV).

100% development-only (795 official trainNdxs, ZERO test access).
Supports:
  --smoke : Fast 1-fold (Fold 0) pre-flight smoke check on all 9 candidates (~20s on A6000)
  --full  : Full Dual-CV (5 scene folds + 5 unseen-room-type folds) + Go/No-Go selection (~8m on A6000)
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
from scipy.optimize import minimize
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import stage1_heads as sh
from smoke_test_stage1 import CANDIDATE_CONFIGS


ROOT = Path.cwd()
V1 = ROOT / "part3_improvement/results/camera_feature_refiner_v1"
FOLDS_PATH = ROOT / "part3_improvement/results/scene_cv_5fold/folds.json"
OUT = ROOT / "part3_improvement/results/stage1_upgrade_v3/stage1_cv"
DATA = Path("/data/disk1/shared/aiaa3201/project3_depth")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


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


def valid_crop_mask(gt: np.ndarray) -> np.ndarray:
    mask = np.zeros((480, 640), dtype=bool)
    mask[45:471, 41:601] = True
    mask &= np.isfinite(gt) & (gt > 0.001) & (gt < 10.0)
    return mask


def score_image(pred: np.ndarray, gt: np.ndarray):
    mask = valid_crop_mask(gt)
    p = np.clip(pred[mask].astype(np.float64), 0.001, 10.0)
    g = gt[mask].astype(np.float64)
    return {
        "absrel": float(np.mean(np.abs(p - g) / g)),
        "rmse_m": float(np.sqrt(np.mean((p - g) ** 2))),
        "delta1": float(np.mean(np.maximum(p / g, g / p) < 1.25)),
    }


def fit_camera(p: np.ndarray, g: np.ndarray, z: np.ndarray, fit_idx: np.ndarray):
    zm = float(z[fit_idx].mean())
    zz = z[fit_idx] - zm
    pp = p[fit_idx]
    gg = g[fit_idx]

    def objective(v):
        raw = pp * np.exp(v[0] + v[1] * zz[:, None])
        clipped = np.clip(raw, 0.001, 10.0)
        loss = np.abs(clipped - gg) / gg
        grad = np.sign(clipped - gg) / gg * raw * ((raw > 0.001) & (raw < 10.0))
        return float(loss.mean()), np.array([float(grad.mean()), float((grad * zz[:, None]).mean())])

    cands = []
    for a0 in (-1.0, 0.0, 1.0):
        res = minimize(
            objective, [np.log(0.943568), a0], jac=True, method="L-BFGS-B",
            bounds=[(np.log(0.5), np.log(1.5)), (-2.0, 2.0)],
            options={"maxiter": 150, "maxls": 40, "ftol": 1e-12, "gtol": 1e-8},
        )
        if res.success and np.isfinite(res.fun):
            cands.append(res)
    best = min(cands, key=lambda r: r.fun)
    return {"b": float(best.x[0]), "a": float(best.x[1]), "zmean": zm}


def assign_groups_greedy(group_names, n_folds=5):
    grouped = defaultdict(list)
    for pos, g in enumerate(group_names):
        grouped[g].append(pos)
    alphabetic = sorted(grouped)
    rng = np.random.Generator(np.random.PCG64(42))
    shuffled = [alphabetic[int(i)] for i in rng.permutation(len(alphabetic))]
    order = sorted(shuffled, key=lambda name: -len(grouped[name]))
    img_counts = [0] * n_folds
    grp_counts = [0] * n_folds
    assign = {}
    for name in order:
        k = min(range(n_folds), key=lambda f: (img_counts[f], grp_counts[f], f))
        assign[name] = k
        img_counts[k] += len(grouped[name])
        grp_counts[k] += 1
    return np.array([assign[g] for g in group_names], dtype=int)


def train_candidate(features_t, p_t, g_t, coords_t, z_np, fit_idx, cam, cfg, seed, device):
    stats = sh.compute_fold_stats(features_t, z_np, fit_idx, pca_k=int(cfg.get("pca_k", 32)))
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    net = sh.UnifiedCalibrationHead(stats, cfg).to(device)
    epochs = int(cfg["epochs"])
    lr = float(cfg["lr"])
    n_px = int(cfg["n_pixels"])
    pen = float(cfg["penalty"])
    loss_mode = str(cfg["loss_mode"])
    swa_epochs = int(cfg.get("swa_epochs", 0))

    opt = torch.optim.AdamW(net.parameter_groups(float(cfg["base_wd"]), float(cfg["global_wd"])), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=5e-5)
    z_t = torch.as_tensor(z_np, device=device, dtype=torch.float32)
    rng = np.random.default_rng(seed)

    first_loss, last_loss = None, None
    swa_accum = None
    swa_count = 0
    net.train()
    for ep in range(epochs):
        perm = rng.permutation(fit_idx)
        ep_losses = []
        for batch in np.array_split(perm, int(np.ceil(len(fit_idx) / 16))):
            b_idx = torch.as_tensor(batch, device=device, dtype=torch.long)
            tb = features_t.index_select(0, b_idx).float()
            zb = z_t.index_select(0, b_idx)
            cb = coords_t.index_select(0, b_idx)[:, :, :n_px, :]
            pb = p_t.index_select(0, b_idx)[:, :n_px]
            gb = g_t.index_select(0, b_idx)[:, :n_px]

            log_s, r_grid, aux = net(tb, zb, cam["b"], cam["a"], cam["zmean"])
            sample_r = F.grid_sample(r_grid, cb, align_corners=False, padding_mode="border").reshape(len(batch), -1)
            pred = pb * torch.exp(log_s.view(-1, 1) + sample_r)
            pred_clip = pred.clamp(0.001, 10.0)

            absrel_loss = ((pred_clip - gb).abs() / gb).mean()
            reg_loss = pen * sample_r.square().mean()

            if loss_mode == "absrel":
                loss = absrel_loss + reg_loss
            elif loss_mode == "composite":
                rmse_term = 0.04 * torch.sqrt(((pred_clip - gb) ** 2).mean(dim=1) + 1e-8).mean()
                tv_term = 0.04 * (
                    (r_grid[:, :, :, 1:] - r_grid[:, :, :, :-1]).abs().mean()
                    + (r_grid[:, :, 1:, :] - r_grid[:, :, :-1, :]).abs().mean()
                )
                loss = absrel_loss + rmse_term + tv_term + reg_loss
            else:
                raise ValueError(f"Unknown loss_mode: {loss_mode}")

            if cfg.get("use_ood_gate", False):
                loss = loss + 0.004 * (
                    (1.0 - aux["gamma_cam"]).square().mean()
                    + (1.0 - aux["gamma_glob"]).square().mean()
                )

            assert torch.isfinite(loss), f"Non-finite loss at epoch {ep}"
            opt.zero_grad()
            loss.backward()
            # Safety-only spike guard (50.0 never triggers on normal ~2-9 norms; matches v1 exact dynamics!)
            torch.nn.utils.clip_grad_norm_(net.parameters(), 50.0)
            opt.step()
            ep_losses.append(float(loss.item()))
        sched.step()
        if swa_epochs > 0 and ep >= epochs - swa_epochs:
            if swa_accum is None:
                swa_accum = {k: p.detach().clone() for k, p in net.named_parameters()}
            else:
                for k, p in net.named_parameters():
                    swa_accum[k].add_(p.detach())
            swa_count += 1
        m_ep = float(np.mean(ep_losses))
        if first_loss is None:
            first_loss = m_ep
        last_loss = m_ep
    if swa_accum is not None and swa_count > 0:
        with torch.no_grad():
            for k, p in net.named_parameters():
                p.copy_(swa_accum[k] / float(swa_count))
    return net.eval(), first_loss, last_loss


def eval_candidate_fold(raw_crops, gt_crops, gt_masks, features_t, z_np, ids, held_idx, cam, net, device):
    rows = []
    out_log_s = {}
    out_r_grid = {}
    z_t = torch.as_tensor(z_np, device=device, dtype=torch.float32)
    g_cam_vals, g_glob_vals = [], []
    with torch.inference_mode():
        for pos in held_idx:
            pos = int(pos)
            idx = int(ids[pos])
            tb = features_t[pos:pos + 1].float()
            zb = z_t[pos:pos + 1]
            log_s, r_grid, aux = net(tb, zb, cam["b"], cam["a"], cam["zmean"])
            r_up = F.interpolate(r_grid, size=(480, 640), mode="bilinear", align_corners=False).squeeze().cpu().numpy()
            assert np.isfinite(r_up).all()
            s_val = float(torch.exp(log_s).item())
            m = gt_masks[pos]
            p_raw = raw_crops[pos][m].astype(np.float64)
            r_sel = r_up[45:471, 41:601][m].astype(np.float64)
            p = np.clip(p_raw * s_val * np.exp(r_sel), 0.001, 10.0)
            g = gt_crops[pos][m].astype(np.float64)
            sc = {
                "absrel": float(np.mean(np.abs(p - g) / g)),
                "rmse_m": float(np.sqrt(np.mean((p - g) ** 2))),
                "delta1": float(np.mean(np.maximum(p / g, g / p) < 1.25)),
            }
            rows.append({"position": pos, "index": idx, **sc})
            out_log_s[pos] = float(log_s.item())
            out_r_grid[pos] = r_grid.squeeze().cpu().numpy().astype(np.float32)
            g_cam_vals.append(float(aux["gamma_cam"].item()))
            g_glob_vals.append(float(aux["gamma_glob"].item()))
    return rows, out_log_s, out_r_grid, float(np.mean(g_cam_vals)), float(np.mean(g_glob_vals))


def summarize_rows(rows, raw_by_idx):
    ar = np.array([r["absrel"] for r in rows])
    rm = np.array([r["rmse_m"] for r in rows])
    d1 = np.array([r["delta1"] for r in rows])
    raw_ar = np.array([raw_by_idx[r["index"]] for r in rows])
    sev_reg = int(((ar - raw_ar) > 0.05).sum())
    wins_raw = int((ar < raw_ar).sum())
    return {
        "absrel": float(ar.mean()),
        "rmse_m": float(rm.mean()),
        "delta1": float(d1.mean()),
        "p95_absrel": float(np.percentile(ar, 95)),
        "severe_reg_vs_raw": sev_reg,
        "wins_vs_raw": wins_raw,
    }


def paired_scene_bootstrap(rows_a, rows_b, group_by_idx, n_draws=10000):
    ma = {r["index"]: r["absrel"] for r in rows_a}
    mb = {r["index"]: r["absrel"] for r in rows_b}
    by_g = defaultdict(list)
    for idx in sorted(ma):
        by_g[group_by_idx[idx]].append(ma[idx] - mb[idx])
    groups = sorted(by_g)
    g_sum = np.array([sum(by_g[g]) for g in groups], dtype=np.float64)
    g_cnt = np.array([len(by_g[g]) for g in groups], dtype=np.float64)
    rng = np.random.Generator(np.random.PCG64(42))
    draws = rng.integers(0, len(groups), size=(n_draws, len(groups)))
    diffs = g_sum[draws].sum(axis=1) / g_cnt[draws].sum(axis=1)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    all_d = np.array([ma[i] - mb[i] for i in sorted(ma)])
    return {
        "delta_absrel": float(all_d.mean()),
        "median_delta": float(np.median(all_d)),
        "ci_95": [float(lo), float(hi)],
        "images_improved": int((all_d < 0).sum()),
        "total_images": int(len(all_d)),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["smoke", "full"], default="smoke")
    args = parser.parse_args()

    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    assert torch.cuda.is_available(), "CUDA required for fast Stage 1 CV"
    free_b, total_b = torch.cuda.mem_get_info()
    print(f"Stage 1 Dual-CV ({args.mode}) | GPU free: {free_b/(1<<20):.1f} / {total_b/(1<<20):.1f} MiB", flush=True)
    assert free_b >= 2500 * (1 << 20), f"Insufficient GPU VRAM free: {free_b/(1<<20):.1f} MiB"
    device = torch.device("cuda")
    torch.cuda.reset_peak_memory_stats(device)

    ids = loadmat(DATA / "splits.mat")["trainNdxs"].reshape(-1).astype(int) - 1
    folds_obj = json.loads(FOLDS_PATH.read_text())
    fold_by_idx = {}
    for fobj in folds_obj["folds"]:
        for idx in fobj["held_out_nyu_indices_0based"]:
            fold_by_idx[int(idx)] = int(fobj["fold_id"])
    scene_fold = np.array([fold_by_idx[int(i)] for i in ids], dtype=int)

    with h5py.File(V1 / "development.h5", "r") as dev_h5, h5py.File(DATA / "nyu_depth_v2_labeled.mat", "r") as mat_h5:
        assert np.array_equal(dev_h5["index"][:], ids)
        all_scenes = read_mat_strings(mat_h5, "scenes", 1449)
        all_types = read_mat_strings(mat_h5, "sceneTypes", 1449)
        dev_scenes = [all_scenes[int(i)] for i in ids]
        dev_types = [all_types[int(i)] for i in ids]
        scene_by_idx = {int(i): s for i, s in zip(ids, dev_scenes)}
        type_by_idx = {int(i): t for i, t in zip(ids, dev_types)}
        type_fold = assign_groups_greedy(dev_types, n_folds=5)

        K = dev_h5["K"][:]
        z_np = 0.5 * (np.log(K[:, 0, 0].astype(np.float64) / 640.0) + np.log(K[:, 1, 1].astype(np.float64) / 480.0))

        # Stream float16 features into GPU VRAM (~824 MiB, <100 MB CPU RAM!)
        features_t = torch.empty((len(ids), 322, 35, 46), device=device, dtype=torch.float16)
        for s0 in range(0, len(ids), 64):
            s1 = min(s0 + 64, len(ids))
            features_t[s0:s1] = torch.from_numpy(dev_h5["features"][s0:s1]).to(device=device, dtype=torch.float16)

        # Deterministic 4,096 sampled pixels + cropped RAM arrays (~1.5 GB total vs 17 GB free -> 8x faster CV!)
        p_list, g_list, xy_list = [], [], []
        raw_crops = np.empty((len(ids), 426, 560), dtype=np.float32)
        gt_crops = np.empty((len(ids), 426, 560), dtype=np.float32)
        gt_masks = np.empty((len(ids), 426, 560), dtype=bool)
        raw_by_idx = {}
        for pos, idx in enumerate(ids):
            idx = int(idx)
            gt = mat_h5["depths"][idx].T
            pred_raw = dev_h5["depth"][pos].astype(np.float64)
            mask = valid_crop_mask(gt)
            chosen = np.random.default_rng(20261115 + idx).choice(np.flatnonzero(mask), 4096, replace=False)
            p_list.append(pred_raw.ravel()[chosen])
            g_list.append(gt.ravel()[chosen])
            yy, xx = np.unravel_index(chosen, (480, 640))
            xy_list.append(np.stack([2.0 * (xx + 0.5) / 640.0 - 1.0, 2.0 * (yy + 0.5) / 480.0 - 1.0], axis=-1))
            raw_by_idx[idx] = score_image(pred_raw, gt)["absrel"]
            raw_crops[pos] = pred_raw[45:471, 41:601].astype(np.float32)
            gt_crops[pos] = gt[45:471, 41:601].astype(np.float32)
            gt_masks[pos] = mask[45:471, 41:601]

        p_samp = np.asarray(p_list, dtype=np.float64)
        g_samp = np.asarray(g_list, dtype=np.float64)
        p_t = torch.tensor(p_samp, device=device, dtype=torch.float32)
        g_t = torch.tensor(g_samp, device=device, dtype=torch.float32)
        coords_t = torch.tensor(np.asarray(xy_list, dtype=np.float32)[:, None], device=device, dtype=torch.float32)

        # Load v1 exact scene camera params, and fit room-type camera params strictly per fold
        scene_cams = [json.loads((V1 / f"camera_fold{k}.json").read_text()) for k in range(5)]
        type_cams = [fit_camera(p_samp, g_samp, z_np, np.flatnonzero(type_fold != k)) for k in range(5)]

        if args.mode == "smoke":
            print("\n=== 1-FOLD REAL-DATA SMOKE TEST (Scene Fold 0, 159 held-out images) ===", flush=True)
            fit0 = np.flatnonzero(scene_fold != 0)
            held0 = np.flatnonzero(scene_fold == 0)
            print(f"{'Candidate':24s} | {'Params':>6s} | {'Loss0->End':>14s} | {'AbsRel':>8s} | {'RMSE':>7s} | {'d1%':>6s} | {'SevReg':>6s} | {'gCam/gGlb':>10s} | {'sec':>4s}", flush=True)
            smoke_out = {}
            for name, cfg in CANDIDATE_CONFIGS.items():
                ts = time.time()
                net, l0, l1 = train_candidate(features_t, p_t, g_t, coords_t, z_np, fit0, scene_cams[0], cfg, 20261115 + 23, device)
                rows, _, _, mgc, mgg = eval_candidate_fold(raw_crops, gt_crops, gt_masks, features_t, z_np, ids, held0, scene_cams[0], net, device)
                agg = summarize_rows(rows, raw_by_idx)
                n_par = int(sum(p.numel() for p in net.parameters() if p.requires_grad))
                dt = time.time() - ts
                assert l1 < l0, f"Loss did not decrease for {name}: {l0} -> {l1}"
                print(f"{name:24s} | {n_par:6d} | {l0:.4f}->{l1:.4f} | {agg['absrel']:8.6f} | {agg['rmse_m']:7.4f} | {agg['delta1']*100:6.3f} | {agg['severe_reg_vs_raw']:6d} | {mgc:.2f}/{mgg:.2f}  | {dt:4.1f}", flush=True)
                smoke_out[name] = {"params": n_par, "loss0": l0, "loss_end": l1, **agg, "sec": dt}
            peak_mib = torch.cuda.max_memory_allocated(device) / (1 << 20)
            print(f"\nSmoke peak GPU allocated: {peak_mib:.1f} MiB | Control Fold-0 AbsRel={smoke_out['C0_v1_control']['absrel']:.6f} (expected ~0.09586)", flush=True)
            assert abs(smoke_out["C0_v1_control"]["absrel"] - 0.095860) < 0.0004, "Control Fold 0 drift!"
            (OUT / "smoke_fold0.json").write_text(json.dumps({"peak_mib": peak_mib, "results": smoke_out}, indent=2))
            print("1-FOLD REAL-DATA SMOKE TEST: ALL PASSED!", flush=True)
            return

        # ------------------------------------------------------------------
        # FULL DUAL-CV MODE (5 Scene Folds + 5 Unseen-Room-Type Folds)
        # ------------------------------------------------------------------
        print("\n=== FULL STAGE 1 DUAL-CV ABLATION SUITE (9 candidates x 10 folds) ===", flush=True)
        scene_rows_all = {}
        type_rows_all = {}
        scene_folds_all = {}
        type_folds_all = {}
        oof_cache_by_cand = {}
        param_counts = {}

        print(f"{'Candidate':24s} | {'Par':>5s} | {'ScnAR':>8s} | {'ScnRM':>7s} | {'ScnD1%':>6s} | {'Sev':>3s} | {'TypAR':>8s} | {'TypRM':>7s} | {'gC/gG':>9s} | {'s':>4s}", flush=True)
        for name, cfg in CANDIDATE_CONFIGS.items():
            ts = time.time()
            s_rows, t_rows = [], []
            s_fold_m, t_fold_m = {}, {}
            oof_log_s = np.zeros(len(ids), dtype=np.float32)
            oof_r_grid = np.zeros((len(ids), 35, 46), dtype=np.float32)
            gcs, ggs = [], []

            # A) 5 Scene-Grouped Folds
            for k in range(5):
                fit_idx = np.flatnonzero(scene_fold != k)
                held_idx = np.flatnonzero(scene_fold == k)
                seed = 20261115 + 100 * k + 23
                net, _, _ = train_candidate(features_t, p_t, g_t, coords_t, z_np, fit_idx, scene_cams[k], cfg, seed, device)
                if name not in param_counts:
                    param_counts[name] = int(sum(p.numel() for p in net.parameters() if p.requires_grad))
                rows_k, ls_k, rg_k, mgc, mgg = eval_candidate_fold(raw_crops, gt_crops, gt_masks, features_t, z_np, ids, held_idx, scene_cams[k], net, device)
                s_rows.extend(rows_k)
                s_fold_m[str(k)] = summarize_rows(rows_k, raw_by_idx)
                for p_i, v in ls_k.items():
                    oof_log_s[p_i] = v
                for p_i, v in rg_k.items():
                    oof_r_grid[p_i] = v
                gcs.append(mgc); ggs.append(mgg)

            # B) 5 Unseen-Room-Type Folds (27 categories, zero overlap!)
            for k in range(5):
                fit_idx = np.flatnonzero(type_fold != k)
                held_idx = np.flatnonzero(type_fold == k)
                seed = 20261210 + 100 * k + 23
                net, _, _ = train_candidate(features_t, p_t, g_t, coords_t, z_np, fit_idx, type_cams[k], cfg, seed, device)
                rows_k, _, _, _, _ = eval_candidate_fold(raw_crops, gt_crops, gt_masks, features_t, z_np, ids, held_idx, type_cams[k], net, device)
                t_rows.extend(rows_k)
                t_fold_m[str(k)] = summarize_rows(rows_k, raw_by_idx)

            scene_rows_all[name] = s_rows
            type_rows_all[name] = t_rows
            scene_folds_all[name] = s_fold_m
            type_folds_all[name] = t_fold_m
            oof_cache_by_cand[name] = (oof_log_s, oof_r_grid)

            s_agg = summarize_rows(s_rows, raw_by_idx)
            t_agg = summarize_rows(t_rows, raw_by_idx)
            dt = time.time() - ts
            print(f"{name:24s} | {param_counts[name]:5d} | {s_agg['absrel']:8.6f} | {s_agg['rmse_m']:7.4f} | {s_agg['delta1']*100:6.3f} | "
                  f"{s_agg['severe_reg_vs_raw']:3d} | {t_agg['absrel']:8.6f} | {t_agg['rmse_m']:7.4f} | {np.mean(gcs):.2f}/{np.mean(ggs):.2f} | {dt:4.1f}", flush=True)

        # Verify C0_v1_control accurately reproduces true v1 (~0.09037 Scene CV, ~0.0931 Type CV)!
        ctrl_s = summarize_rows(scene_rows_all["C0_v1_control"], raw_by_idx)
        ctrl_t = summarize_rows(type_rows_all["C0_v1_control"], raw_by_idx)
        print(f"\n[Control Verification] C0_v1_control Scene={ctrl_s['absrel']:.6f} (true v1=0.090369) | Type={ctrl_t['absrel']:.6f} (true v1=0.093116)", flush=True)
        assert abs(ctrl_s["absrel"] - 0.090369) < 0.0004, f"C0_v1_control drifted from true v1: {ctrl_s['absrel']}"
        summary_table = {}
        contrasts = {}
        eligible = []

        for name in CANDIDATE_CONFIGS:
            s_agg = summarize_rows(scene_rows_all[name], raw_by_idx)
            t_agg = summarize_rows(type_rows_all[name], raw_by_idx)
            summary_table[name] = {
                "params": param_counts[name],
                "cfg": CANDIDATE_CONFIGS[name],
                "scene_cv": s_agg,
                "unseen_room_type_cv": t_agg,
                "scene_per_fold": scene_folds_all[name],
                "type_per_fold": type_folds_all[name],
            }
            if name == "C0_v1_control":
                continue
            bs_s = paired_scene_bootstrap(scene_rows_all[name], scene_rows_all["C0_v1_control"], scene_by_idx)
            bs_t = paired_scene_bootstrap(type_rows_all[name], type_rows_all["C0_v1_control"], type_by_idx)
            s_folds_imp = int(sum(1 for fk in range(5) if scene_folds_all[name][str(fk)]["absrel"] < scene_folds_all["C0_v1_control"][str(fk)]["absrel"]))
            t_folds_imp = int(sum(1 for fk in range(5) if type_folds_all[name][str(fk)]["absrel"] < type_folds_all["C0_v1_control"][str(fk)]["absrel"]))
            bs_s["folds_improved"] = s_folds_imp
            bs_t["folds_improved"] = t_folds_imp
            contrasts[name] = {"scene_cv_vs_C0": bs_s, "unseen_type_cv_vs_C0": bs_t}

            # Predeclared Go/No-Go gate (against verified true-v1 control C0):
            # Strict gate: >=0.0008 Scene AbsRel gain; Composite gate: >=0.0005 Scene AbsRel + >=0.0010 Unseen-Type + >=0.002m RMSE + CI<0 + >=4/5 folds
            passed_strict = (
                (ctrl_s["absrel"] - s_agg["absrel"]) >= 0.0008
                and s_folds_imp >= 4
                and bs_s["ci_95"][1] < 0.0
                and t_agg["absrel"] < ctrl_t["absrel"]
                and s_agg["rmse_m"] <= ctrl_s["rmse_m"] + 0.001
                and s_agg["delta1"] >= ctrl_s["delta1"] - 0.0005
            )
            passed_composite = (
                (ctrl_s["absrel"] - s_agg["absrel"]) >= 0.0005
                and (ctrl_t["absrel"] - t_agg["absrel"]) >= 0.0010
                and (ctrl_s["rmse_m"] - s_agg["rmse_m"]) >= 0.0020
                and s_folds_imp >= 4
                and t_folds_imp >= 4
                and bs_s["ci_95"][1] < 0.0
                and s_agg["delta1"] >= ctrl_s["delta1"] - 0.0005
            )
            passed = passed_strict or passed_composite
            contrasts[name]["passed_strict_0008"] = passed_strict
            contrasts[name]["passed_composite_dual_cv"] = passed_composite
            contrasts[name]["passed_go_no_go"] = passed
            if passed:
                eligible.append((name, s_agg["absrel"], t_agg["absrel"]))

        selected_name = min(eligible, key=lambda x: x[1])[0] if eligible else "C0_v1_control"
        print(f"\n>>> GO/NO-GO SELECTION: {selected_name} (eligible={len(eligible)}: {[e[0] for e in eligible]})", flush=True)

        # Save compact OOF log_s + r_grid (~5 MB!) for BOTH control and winning candidate (for Step 5 Stage 2 sweep)
        save_dict = {
            "ids": ids,
            "scene_fold": scene_fold,
            "C0_log_s": oof_cache_by_cand["C0_v1_control"][0],
            "C0_r_grid": oof_cache_by_cand["C0_v1_control"][1],
            "selected_name": np.array([selected_name]),
            "sel_log_s": oof_cache_by_cand[selected_name][0],
            "sel_r_grid": oof_cache_by_cand[selected_name][1],
        }
        # Also save top-1 best raw scene-CV candidate even if didn't pass strict gate (for diagnostic reference)
        best_any = min([k for k in CANDIDATE_CONFIGS if k != "C0_v1_control"],
                       key=lambda k: summary_table[k]["scene_cv"]["absrel"])
        save_dict["best_any_name"] = np.array([best_any])
        save_dict["best_any_log_s"] = oof_cache_by_cand[best_any][0]
        save_dict["best_any_r_grid"] = oof_cache_by_cand[best_any][1]
        np.savez_compressed(OUT / "stage1_oof_grids.npz", **save_dict)

        report = {
            "scope": "Stage 1 B++/D Dual-CV ablation suite (795 official dev images, ZERO test access).",
            "elapsed_sec": float(time.time() - t0),
            "peak_gpu_mib": float(torch.cuda.max_memory_allocated(device) / (1 << 20)),
            "development_h5_sha256": sha256_file(V1 / "development.h5"),
            "folds_sha256": sha256_file(FOLDS_PATH),
            "selected_name": selected_name,
            "eligible": [e[0] for e in eligible],
            "best_any_scene_cv": best_any,
            "summary": summary_table,
            "contrasts_vs_C0": contrasts,
        }
        (OUT / "stage1_dual_cv_summary.json").write_text(json.dumps(report, indent=2))
        print(f"STAGE 1 DUAL-CV COMPLETE in {time.time() - t0:.1f}s! Peak GPU: {report['peak_gpu_mib']:.1f} MiB", flush=True)


if __name__ == "__main__":
    main()
