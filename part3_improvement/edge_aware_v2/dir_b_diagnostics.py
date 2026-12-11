"""Direction B diagnostic ablations (development-only, zero test access).

1. Global vs Local branch decomposition on the official 5 scene-grouped folds:
   - camera_only
   - camera_global_only (323 params: global pooled features only)
   - camera_local_only_linear (322 params: zero-mean local features only)
   - camera_local_only_mlp (5,184 params: zero-mean local MLP only)
   - camera_linear_full (645 params: reproduce v1 linear)
   - camera_mlp_full (5,507 params: reproduce v1 nonlinear)
2. Physical focal-length vs metric-scale coupling on the 795 NYU development images.
3. Cross-category generalization: 5-fold Leave-Room-Type-Out CV on the 795 dev images
   using NYU official sceneTypes (unseen room categories vs unseen rooms).
"""
from collections import defaultdict
from pathlib import Path
import hashlib
import json
import sys
import time

import h5py
import numpy as np
from scipy.io import loadmat
from scipy.optimize import minimize
from scipy.stats import pearsonr, spearmanr
import torch
import torch.nn.functional as F


ROOT = Path.cwd()
V1 = ROOT / "part3_improvement/results/camera_feature_refiner_v1"
FOLDS_PATH = ROOT / "part3_improvement/results/scene_cv_5fold/folds.json"
OUT = ROOT / "part3_improvement/results/edge_aware_v2/dir_b_diagnostics"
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
        units = a.reshape(-1, order="F")
        text = units.astype("<u2").tobytes().decode("utf-16-le")
    elif a.dtype.kind == "S":
        text = b"".join(a.reshape(-1).tolist()).decode("utf-8")
    elif a.dtype.kind == "U":
        text = "".join(a.reshape(-1).tolist())
    else:
        raise ValueError(f"Unsupported string dtype: {a.dtype}")
    return text.rstrip("\x00")


def read_mat_strings(handle, field: str, n: int):
    ds = handle[field]
    vals = ds[()]
    assert vals.size == n, (field, ds.shape, n)
    if h5py.check_dtype(ref=ds.dtype) is not None:
        return [decode_chars(handle[ref][()]) for ref in vals.reshape(-1)]
    return [decode_chars(np.asarray(v)) for v in vals.reshape(-1)]


def select_device():
    if torch.cuda.is_available():
        free_b, total_b = torch.cuda.mem_get_info()
        print(f"CUDA free: {free_b / (1 << 20):.1f} / {total_b / (1 << 20):.1f} MiB", flush=True)
        if free_b >= 400 * (1 << 20):
            return torch.device("cuda")
    return torch.device("cpu")


def valid_crop_mask(gt: np.ndarray) -> np.ndarray:
    mask = np.zeros((480, 640), dtype=bool)
    mask[45:471, 41:601] = True
    mask &= np.isfinite(gt) & (gt > 0.001) & (gt < 10.0)
    return mask


def score_image(pred: np.ndarray, gt: np.ndarray):
    mask = valid_crop_mask(gt)
    p = np.clip(pred[mask].astype(np.float64), 0.001, 10.0)
    g = gt[mask].astype(np.float64)
    absrel = float(np.mean(np.abs(p - g) / g))
    rmse_m = float(np.sqrt(np.mean((p - g) ** 2)))
    delta1 = float(np.mean(np.maximum(p / g, g / p) < 1.25))
    return {"absrel": absrel, "rmse_m": rmse_m, "delta1": delta1}


def fit_scalar(p: np.ndarray, g: np.ndarray, fit_idx: np.ndarray) -> float:
    pp = p[fit_idx]
    gg = g[fit_idx]

    def objective(v):
        raw = pp * np.exp(v[0])
        clipped = np.clip(raw, 0.001, 10.0)
        loss = np.abs(clipped - gg) / gg
        grad = np.sign(clipped - gg) / gg * raw * ((raw > 0.001) & (raw < 10.0))
        return float(loss.mean()), np.array([float(grad.mean())])

    res = minimize(
        objective,
        [np.log(0.943568)],
        jac=True,
        method="L-BFGS-B",
        bounds=[(np.log(0.5), np.log(1.5))],
        options={"maxiter": 150, "ftol": 1e-12, "gtol": 1e-8},
    )
    assert res.success and np.isfinite(res.fun)
    return float(np.exp(res.x[0]))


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
            objective,
            [np.log(0.943568), a0],
            jac=True,
            method="L-BFGS-B",
            bounds=[(np.log(0.5), np.log(1.5)), (-2.0, 2.0)],
            options={"maxiter": 150, "maxls": 40, "ftol": 1e-12, "gtol": 1e-8},
        )
        if res.success and np.isfinite(res.fun):
            cands.append(res)
    best = min(cands, key=lambda r: r.fun)
    return {"b": float(best.x[0]), "a": float(best.x[1]), "zmean": zm, "fit_sample_absrel": float(best.fun)}


def camera_scales(cam, z):
    return np.exp(cam["b"] + cam["a"] * (z - cam["zmean"]))


class DecomposedHead(torch.nn.Module):
    """Exact v1 Head parameterized by mode: global_only | local_linear | local_mlp | linear | mlp."""

    def __init__(self, stats, mode: str):
        super().__init__()
        assert mode in {"global_only", "local_linear", "local_mlp", "linear", "mlp"}
        self.mode = mode
        for name, value in zip(("mu", "std", "localstd"), stats):
            self.register_buffer(name, torch.as_tensor(value, dtype=torch.float32)[None, :, None, None])

        if mode in {"global_only", "linear", "mlp"}:
            self.global_head = torch.nn.Conv2d(322, 1, 1)
            torch.nn.init.zeros_(self.global_head.weight)
            torch.nn.init.zeros_(self.global_head.bias)
        else:
            self.global_head = None

        if mode in {"local_linear", "linear"}:
            self.local_head = torch.nn.Conv2d(322, 1, 1, bias=False)
            torch.nn.init.zeros_(self.local_head.weight)
        elif mode in {"local_mlp", "mlp"}:
            self.local_head = torch.nn.Sequential(
                torch.nn.Conv2d(322, 16, 1),
                torch.nn.SiLU(),
                torch.nn.Conv2d(16, 1, 1, bias=False),
            )
            torch.nn.init.zeros_(self.local_head[-1].weight)
        else:
            self.local_head = None

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        p = t.mean((2, 3), keepdim=True)
        out = 0.0
        if self.global_head is not None:
            g = self.global_head(((p - self.mu) / self.std).clamp(-6.0, 6.0))
            out = out + g
        if self.local_head is not None:
            local = self.local_head(((t - p) / self.localstd).clamp(-6.0, 6.0))
            out = out + (local - local.mean((2, 3), keepdim=True))
        elif isinstance(out, torch.Tensor):
            out = out.expand(-1, -1, t.shape[2], t.shape[3])
        return 0.25 * torch.tanh(out / 0.25)


def compute_stats_gpu(features_gpu_f16: torch.Tensor, fit_idx: np.ndarray):
    """Exact channel normalization stats computed cleanly on GPU/CPU tensor."""
    idx_t = torch.as_tensor(fit_idx, device=features_gpu_f16.device, dtype=torch.long)
    x = features_gpu_f16.index_select(0, idx_t).float()
    means = x.mean((2, 3))
    mu = means.mean(0).cpu().numpy()
    std = means.std(0, unbiased=False).clamp_min(1e-3).cpu().numpy()
    localstd = x.var((2, 3), unbiased=False).mean(0).sqrt().clamp_min(1e-3).cpu().numpy()
    return [mu.astype(np.float32), std.astype(np.float32), localstd.astype(np.float32)]


def train_head(features_t, p_t, g_t, coords_t, fit_idx, scale_t, mode: str, seed: int, device):
    stats = compute_stats_gpu(features_t, fit_idx)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    net = DecomposedHead(stats, mode).to(device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, 20, eta_min=5e-5)
    rng = np.random.default_rng(seed)

    for _epoch in range(20):
        perm = rng.permutation(fit_idx)
        for batch in np.array_split(perm, int(np.ceil(len(fit_idx) / 16))):
            b_idx = torch.as_tensor(batch, device=device, dtype=torch.long)
            tb = features_t.index_select(0, b_idx).float()
            cb = coords_t.index_select(0, b_idx)
            pb = p_t.index_select(0, b_idx)
            gb = g_t.index_select(0, b_idx)
            sb = scale_t.index_select(0, b_idx)

            r = net(tb)
            sample = F.grid_sample(r, cb, align_corners=False, padding_mode="border").reshape(len(batch), -1)
            pred = pb * sb[:, None] * sample.exp()
            loss = ((pred.clamp(0.001, 10.0) - gb).abs() / gb).mean() + 0.15 * sample.square().mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        scheduler.step()
    return net.eval()


def eval_fold(dev_h5, mat_h5, features_t, ids, held_idx, scale_vec, net, device):
    rows = []
    with torch.inference_mode():
        for pos in held_idx:
            pred = dev_h5["depth"][int(pos)].astype(np.float64) * float(scale_vec[pos])
            if net is not None:
                tb = features_t[int(pos):int(pos) + 1].float()
                r = F.interpolate(net(tb), size=(480, 640), mode="bilinear", align_corners=False).squeeze().cpu().numpy()
                pred = pred * np.exp(r.astype(np.float64))
            gt = mat_h5["depths"][int(ids[pos])].T
            rows.append({"position": int(pos), "index": int(ids[pos]), **score_image(pred, gt)})
    return rows


def avg_metrics(rows):
    return {k: float(np.mean([r[k] for r in rows])) for k in ("absrel", "rmse_m", "delta1")}


def paired_scene_bootstrap(rows_a, rows_b, group_by_index, n_draws=10000):
    map_a = {r["index"]: r["absrel"] for r in rows_a}
    map_b = {r["index"]: r["absrel"] for r in rows_b}
    by_group = defaultdict(list)
    for idx in sorted(map_a):
        by_group[group_by_index[idx]].append(map_a[idx] - map_b[idx])
    groups = sorted(by_group)
    g_sum = np.array([sum(by_group[g]) for g in groups], dtype=np.float64)
    g_cnt = np.array([len(by_group[g]) for g in groups], dtype=np.float64)
    rng = np.random.Generator(np.random.PCG64(42))
    draws = rng.integers(0, len(groups), size=(n_draws, len(groups)))
    diffs = g_sum[draws].sum(axis=1) / g_cnt[draws].sum(axis=1)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    all_d = np.array([map_a[i] - map_b[i] for i in sorted(map_a)])
    groups_improved = int(sum(1 for g in groups if sum(by_group[g]) < 0))
    return {
        "delta_absrel": float(all_d.mean()),
        "median_delta_absrel": float(np.median(all_d)),
        "images_improved": int((all_d < 0).sum()),
        "total_images": int(len(all_d)),
        "groups_improved": groups_improved,
        "total_groups": int(len(groups)),
        "scene_bootstrap_95_ci": [float(lo), float(hi)],
    }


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
    folds = np.array([assign[g] for g in group_names], dtype=int)
    return assign, folds, img_counts, grp_counts


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    device = select_device()
    if device.type == "cpu":
        torch.set_num_threads(8)
    print(f"Using device: {device}", flush=True)

    ids = loadmat(DATA / "splits.mat")["trainNdxs"].reshape(-1).astype(int) - 1
    folds_obj = json.loads(FOLDS_PATH.read_text())
    fold_by_index = {}
    for fobj in folds_obj["folds"]:
        fid = int(fobj["fold_id"])
        for idx in fobj["held_out_nyu_indices_0based"]:
            fold_by_index[int(idx)] = fid
    scene_fold = np.array([fold_by_index[int(i)] for i in ids], dtype=int)

    with h5py.File(V1 / "development.h5", "r") as dev_h5, h5py.File(DATA / "nyu_depth_v2_labeled.mat", "r") as mat_h5:
        assert np.array_equal(dev_h5["index"][:], ids)
        assert dev_h5["done"][:].all()

        all_scenes = read_mat_strings(mat_h5, "scenes", 1449)
        all_scene_types = read_mat_strings(mat_h5, "sceneTypes", 1449)
        dev_scenes = [all_scenes[int(i)] for i in ids]
        dev_types = [all_scene_types[int(i)] for i in ids]
        scene_by_index = {int(i): s for i, s in zip(ids, dev_scenes)}
        type_by_index = {int(i): t for i, t in zip(ids, dev_types)}

        K = dev_h5["K"][:]
        fx = K[:, 0, 0].astype(np.float64)
        fy = K[:, 1, 1].astype(np.float64)
        z = 0.5 * (np.log(fx / 640.0) + np.log(fy / 480.0))

        # Stream float16 features directly into GPU tensor (~824 MiB VRAM, <100 MB CPU RAM!)
        print("Streaming float16 features directly to GPU...", flush=True)
        features_t = torch.empty((len(ids), 322, 35, 46), device=device, dtype=torch.float16)
        for s0 in range(0, len(ids), 64):
            s1 = min(s0 + 64, len(ids))
            features_t[s0:s1] = torch.from_numpy(dev_h5["features"][s0:s1]).to(device=device, dtype=torch.float16)
        print("Loaded features_t on device.", flush=True)

        p_list, g_list, xy_list = [], [], []
        focal_records = []
        raw_rows = []
        for pos, idx in enumerate(ids):
            gt = mat_h5["depths"][int(idx)].T
            pred_raw = dev_h5["depth"][pos].astype(np.float64)
            mask = valid_crop_mask(gt)
            valid_flat = np.flatnonzero(mask)
            chosen = np.random.default_rng(20261115 + int(idx)).choice(valid_flat, 4096, replace=False)
            p_list.append(pred_raw.ravel()[chosen])
            g_list.append(gt.ravel()[chosen])
            yy, xx = np.unravel_index(chosen[:2048], (480, 640))
            xy_list.append(np.stack([2.0 * (xx + 0.5) / 640.0 - 1.0, 2.0 * (yy + 0.5) / 480.0 - 1.0], axis=-1))

            opt_log_scale = float(np.median(np.log(gt[mask]) - np.log(np.clip(pred_raw[mask], 1e-6, None))))
            sc = score_image(pred_raw, gt)
            raw_rows.append({"position": int(pos), "index": int(idx), **sc})
            focal_records.append({
                "index": int(idx),
                "scene": dev_scenes[pos],
                "scene_type": dev_types[pos],
                "fx": float(fx[pos]),
                "fy": float(fy[pos]),
                "z": float(z[pos]),
                "opt_log_scale": opt_log_scale,
                "raw_absrel": sc["absrel"],
            })

        p_samp = np.asarray(p_list, dtype=np.float64)
        g_samp = np.asarray(g_list, dtype=np.float64)
        p_t = torch.tensor(p_samp[:, :2048], device=device, dtype=torch.float32)
        g_t = torch.tensor(g_samp[:, :2048], device=device, dtype=torch.float32)
        coords_t = torch.tensor(np.asarray(xy_list, dtype=np.float32)[:, None], device=device, dtype=torch.float32)

        # ---- EXPERIMENT B2: Physical focal-length vs scale coupling ----
        opt_ls = np.array([r["opt_log_scale"] for r in focal_records])
        r_pear, p_pear = pearsonr(z, opt_ls)
        r_spear, p_spear = spearmanr(z, opt_ls)
        z_c = z - z.mean()
        ols_slope = float(np.dot(z_c, opt_ls - opt_ls.mean()) / np.dot(z_c, z_c))
        ols_intercept = float(opt_ls.mean())
        b2_summary = {
            "n_images": 795,
            "true_kinect_fx_fy_px": [518.8579, 519.4696],
            "predicted_fx_stats": {
                "mean": float(fx.mean()), "std": float(fx.std()),
                "min": float(fx.min()), "p05": float(np.percentile(fx, 5)),
                "median": float(np.median(fx)), "p95": float(np.percentile(fx, 95)),
                "max": float(fx.max()),
            },
            "predicted_fy_stats": {
                "mean": float(fy.mean()), "std": float(fy.std()),
                "min": float(fy.min()), "median": float(np.median(fy)), "max": float(fy.max()),
            },
            "opt_log_scale_stats": {
                "mean": float(opt_ls.mean()), "std": float(opt_ls.std()),
                "median_scale_multiplier": float(np.exp(np.median(opt_ls))),
                "p05": float(np.percentile(opt_ls, 5)), "p95": float(np.percentile(opt_ls, 95)),
            },
            "pearson_r_z_vs_opt_log_scale": float(r_pear),
            "pearson_p": float(p_pear),
            "spearman_rho_z_vs_opt_log_scale": float(r_spear),
            "spearman_p": float(p_spear),
            "ols_slope_log_scale_on_z": ols_slope,
            "ols_intercept_at_zmean": ols_intercept,
            "r_squared": float(r_pear ** 2),
        }
        print("B2 Focal-Scale Coupling:", json.dumps(b2_summary, indent=2), flush=True)

        # ---- EXPERIMENT B1: Global vs Local Decomposition on Official 5 Scene Folds ----
        print("\n=== Experiment B1: Global vs Local Decomposition (5 Scene Folds) ===", flush=True)
        modes = ["global_only", "local_linear", "local_mlp", "linear", "mlp"]
        b1_rows = {"raw": raw_rows, "scalar": [], "camera": []}
        for m in modes:
            b1_rows[m] = []
        b1_fold_metrics = {}
        param_counts = {}

        for k in range(5):
            fit_idx = np.flatnonzero(scene_fold != k)
            held_idx = np.flatnonzero(scene_fold == k)
            s_const = fit_scalar(p_samp, g_samp, fit_idx)
            cam = json.loads((V1 / f"camera_fold{k}.json").read_text())
            s_vec_const = np.full(len(ids), s_const, dtype=np.float64)
            s_vec_cam = camera_scales(cam, z)

            r_sca = eval_fold(dev_h5, mat_h5, features_t, ids, held_idx, s_vec_const, None, device)
            r_cam = eval_fold(dev_h5, mat_h5, features_t, ids, held_idx, s_vec_cam, None, device)
            b1_rows["scalar"].extend(r_sca)
            b1_rows["camera"].extend(r_cam)
            b1_fold_metrics[str(k)] = {"scalar": avg_metrics(r_sca), "camera": avg_metrics(r_cam)}

            s_cam_t = torch.tensor(s_vec_cam, device=device, dtype=torch.float32)
            seed = 20261115 + 100 * k + 23
            for m in modes:
                net = train_head(features_t, p_t, g_t, coords_t, fit_idx, s_cam_t, m, seed, device)
                if m not in param_counts:
                    param_counts[m] = int(sum(p.numel() for p in net.parameters()))
                r_m = eval_fold(dev_h5, mat_h5, features_t, ids, held_idx, s_vec_cam, net, device)
                b1_rows[m].extend(r_m)
                b1_fold_metrics[str(k)][m] = avg_metrics(r_m)
            print(f"Scene Fold {k} done: cam={b1_fold_metrics[str(k)]['camera']['absrel']:.6f}, "
                  f"glob={b1_fold_metrics[str(k)]['global_only']['absrel']:.6f}, "
                  f"loc_mlp={b1_fold_metrics[str(k)]['local_mlp']['absrel']:.6f}, "
                  f"mlp={b1_fold_metrics[str(k)]['mlp']['absrel']:.6f}", flush=True)

        b1_summary = {k: avg_metrics(v) for k, v in b1_rows.items()}
        b1_contrasts = {
            "global_only minus camera": paired_scene_bootstrap(b1_rows["global_only"], b1_rows["camera"], scene_by_index),
            "local_linear minus camera": paired_scene_bootstrap(b1_rows["local_linear"], b1_rows["camera"], scene_by_index),
            "local_mlp minus camera": paired_scene_bootstrap(b1_rows["local_mlp"], b1_rows["camera"], scene_by_index),
            "linear minus global_only": paired_scene_bootstrap(b1_rows["linear"], b1_rows["global_only"], scene_by_index),
            "mlp minus global_only": paired_scene_bootstrap(b1_rows["mlp"], b1_rows["global_only"], scene_by_index),
            "mlp minus local_mlp": paired_scene_bootstrap(b1_rows["mlp"], b1_rows["local_mlp"], scene_by_index),
            "mlp minus linear": paired_scene_bootstrap(b1_rows["mlp"], b1_rows["linear"], scene_by_index),
        }
        for cname in b1_contrasts:
            ma, mb = cname.split(" minus ")
            b1_contrasts[cname]["folds_improved"] = int(
                sum(1 for fk in range(5) if b1_fold_metrics[str(fk)][ma]["absrel"] < b1_fold_metrics[str(fk)][mb]["absrel"])
            )
        print("B1 Summary:", json.dumps(b1_summary, indent=2), flush=True)
        print("B1 Contrasts:", json.dumps(b1_contrasts, indent=2), flush=True)

        # ---- EXPERIMENT B3: Leave-Room-Type-Out 5-Fold CV ----
        print("\n=== Experiment B3: Leave-Room-Type-Out 5-Fold CV ===", flush=True)
        type_assign, type_fold, type_img_counts, type_grp_counts = assign_groups_greedy(dev_types, n_folds=5)
        unique_types = sorted(set(dev_types))
        print(f"Total room types in 795 dev: {len(unique_types)}, fold image counts: {type_img_counts}, type counts: {type_grp_counts}", flush=True)

        b3_modes = ["global_only", "linear", "mlp"]
        b3_rows = {"raw": raw_rows, "scalar": [], "camera": []}
        for m in b3_modes:
            b3_rows[m] = []
        b3_fold_metrics = {}

        for k in range(5):
            fit_idx = np.flatnonzero(type_fold != k)
            held_idx = np.flatnonzero(type_fold == k)
            s_const = fit_scalar(p_samp, g_samp, fit_idx)
            cam = fit_camera(p_samp, g_samp, z, fit_idx)
            s_vec_const = np.full(len(ids), s_const, dtype=np.float64)
            s_vec_cam = camera_scales(cam, z)

            r_sca = eval_fold(dev_h5, mat_h5, features_t, ids, held_idx, s_vec_const, None, device)
            r_cam = eval_fold(dev_h5, mat_h5, features_t, ids, held_idx, s_vec_cam, None, device)
            b3_rows["scalar"].extend(r_sca)
            b3_rows["camera"].extend(r_cam)
            b3_fold_metrics[str(k)] = {
                "held_images": int(len(held_idx)),
                "held_room_types": sorted({dev_types[i] for i in held_idx}),
                "camera_params": cam,
                "scalar": avg_metrics(r_sca),
                "camera": avg_metrics(r_cam),
            }

            s_cam_t = torch.tensor(s_vec_cam, device=device, dtype=torch.float32)
            seed = 20261210 + 100 * k + 23
            for m in b3_modes:
                net = train_head(features_t, p_t, g_t, coords_t, fit_idx, s_cam_t, m, seed, device)
                r_m = eval_fold(dev_h5, mat_h5, features_t, ids, held_idx, s_vec_cam, net, device)
                b3_rows[m].extend(r_m)
                b3_fold_metrics[str(k)][m] = avg_metrics(r_m)
            print(f"RoomType Fold {k} ({len(held_idx)} imgs) done: "
                  f"raw={avg_metrics([raw_rows[i] for i in held_idx])['absrel']:.5f}, "
                  f"cam={b3_fold_metrics[str(k)]['camera']['absrel']:.5f}, "
                  f"glob={b3_fold_metrics[str(k)]['global_only']['absrel']:.5f}, "
                  f"mlp={b3_fold_metrics[str(k)]['mlp']['absrel']:.5f}", flush=True)

        b3_summary = {k: avg_metrics(v) for k, v in b3_rows.items()}
        # Per-room-type breakdown comparing scene-grouped vs leave-room-type-out
        b1_by_m = {m: {r["index"]: r["absrel"] for r in b1_rows[m]} for m in ("raw", "scalar", "camera", "global_only", "mlp")}
        b3_by_m = {m: {r["index"]: r["absrel"] for r in b3_rows[m]} for m in ("raw", "scalar", "camera", "global_only", "mlp")}
        per_room_type = {}
        for rt in sorted(unique_types, key=lambda t: -dev_types.count(t)):
            rt_indices = [int(i) for i, t in zip(ids, dev_types) if t == rt]
            per_room_type[rt] = {
                "images": len(rt_indices),
                "raw": float(np.mean([b1_by_m["raw"][i] for i in rt_indices])),
                "scene_cv_camera": float(np.mean([b1_by_m["camera"][i] for i in rt_indices])),
                "scene_cv_mlp": float(np.mean([b1_by_m["mlp"][i] for i in rt_indices])),
                "unseen_type_camera": float(np.mean([b3_by_m["camera"][i] for i in rt_indices])),
                "unseen_type_global": float(np.mean([b3_by_m["global_only"][i] for i in rt_indices])),
                "unseen_type_mlp": float(np.mean([b3_by_m["mlp"][i] for i in rt_indices])),
            }

        output = {
            "scope": "Development-only Direction B diagnostics (795 official trainNdxs, zero test access).",
            "elapsed_sec": float(time.time() - t0),
            "device": str(device),
            "development_h5_sha256": sha256_file(V1 / "development.h5"),
            "folds_sha256": sha256_file(FOLDS_PATH),
            "param_counts": param_counts,
            "b1_decomposition_scene_cv": {
                "summary": b1_summary,
                "per_fold": b1_fold_metrics,
                "contrasts": b1_contrasts,
            },
            "b2_focal_scale_physics": b2_summary,
            "b3_leave_room_type_out_cv": {
                "n_room_types": len(unique_types),
                "fold_image_counts": type_img_counts,
                "fold_type_counts": type_grp_counts,
                "summary": b3_summary,
                "per_fold": b3_fold_metrics,
                "per_room_type": per_room_type,
            },
        }
        (OUT / "dir_b_diagnostics.json").write_text(json.dumps(output, indent=2))
        (OUT / "focal_records.json").write_text(json.dumps(focal_records))
        print(f"\nALL DIRECTION B DIAGNOSTICS COMPLETE in {time.time() - t0:.1f}s", flush=True)
        print("B3 Unseen-Room-Type Summary:", json.dumps(b3_summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
