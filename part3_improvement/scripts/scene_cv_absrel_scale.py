"""Scene-grouped five-fold scale calibration, then optional full-development fit.

Install in proj3_team/part3_improvement/scripts/. Requires the frozen folds.json
from build_scene_folds.py and all 795 cached development predictions.
Modes: cv (default), freeze. Neither mode opens Part 2 test predictions or test GT.
"""
from pathlib import Path
import argparse
import csv
import hashlib
import json

import numpy as np

LOW, HIGH = 0.001, 10.0
BOUNDS = (0.5, 2.0)
LEVELS = 4
SPEC = {
    "objective": "Equal-image AbsRel, ALL valid crop pixels, clip(scale * raw_prediction)",
    "crop": "[45:471,41:601]",
    "gt_range_m_exclusive": [LOW, HIGH],
    "prediction_clip_m": [LOW, HIGH],
    "scale_bounds": list(BOUNDS),
    "search": "65-point geometric grid, three local 17-point refinements; include s=1",
    "tie_break": "smaller abs(log(scale)), then smaller scale",
    "aggregation": "Equal mean of per-image metrics; never equal mean of fold means",
    "pixel_sampling": False,
}


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def vectors(pred, gt):
    if pred.shape != (480, 640) or gt.shape != (480, 640):
        raise ValueError("Expected 480x640 predictions and ground truth")
    if not np.isfinite(pred).all() or not (pred > 0).all():
        raise ValueError("Invalid raw prediction")
    g = gt[45:471, 41:601]
    mask = np.isfinite(g) & (g > LOW) & (g < HIGH)
    if not mask.any():
        raise ValueError("No valid ground-truth pixels")
    return pred[45:471, 41:601][mask].astype(np.float64), g[mask].astype(np.float64)


def absrel_curve(p, g, grid):
    """Full-pixel clipped AbsRel at every grid point, using piecewise-linear events.

    Each pixel has slope changes at LOW/p, g/p and HIGH/p. Binning these events
    avoids allocating a pixels-by-scales matrix or repeatedly subsampling pixels.
    """
    grid = np.asarray(grid, dtype=np.float64)
    if np.any(np.diff(grid) <= 0) or np.any(grid <= 0):
        raise ValueError("Scale grid must be positive and strictly increasing")
    if p.shape != g.shape or not len(p):
        raise ValueError("Mismatched or empty valid vectors")
    n = len(p)
    a = np.zeros(len(grid) + 1, dtype=np.float64)
    b = np.zeros_like(a)
    ratio = p / g
    for threshold, slope, intercept in [
        (LOW / p, -ratio, LOW / g),
        (g / p, 2 * ratio, np.full(n, -2.0)),
        (HIGH / p, -ratio, HIGH / g),
    ]:
        bins = np.searchsorted(grid, threshold, side="left")
        a += np.bincount(bins, weights=slope, minlength=len(grid) + 1) / n
        b += np.bincount(bins, weights=intercept, minlength=len(grid) + 1) / n
    result = np.mean(1 - LOW / g) + grid * np.cumsum(a)[:-1] + np.cumsum(b)[:-1]
    if not np.isfinite(result).all() or result.min() < -1e-7:
        raise RuntimeError("Numerically invalid search objective")
    return np.maximum(result, 0)


def metrics(p, g, scale):
    p = np.clip(scale * p, LOW, HIGH)
    return {
        "absrel": float(np.mean(np.abs(p - g) / g)),
        "rmse_m": float(np.sqrt(np.mean((p - g) ** 2))),
        "delta1": float(np.mean(np.maximum(p / g, g / p) < 1.25)),
    }


def curve_table(cache, source, indices, grid):
    table = np.empty((len(indices), len(grid)), dtype=np.float64)
    for pos, index in enumerate(indices):
        p, g = vectors(cache["depth_m"][pos], source["depths"][int(index)].T)
        table[pos] = absrel_curve(p, g, grid)
        if (pos + 1) % 200 == 0 or pos + 1 == len(indices):
            print(f"  Full-pixel objectives: {pos + 1}/{len(indices)}", flush=True)
    return table


def search(cache, source, indices, fit_positions):
    grids = [np.unique(np.r_[np.geomspace(*BOUNDS, 65), 1.0])
             for _ in fit_positions]
    records = None
    for level in range(LEVELS):
        combined = np.unique(np.concatenate(grids))
        print(f"Search level {level + 1}/{LEVELS}; {len(combined)} shared scales", flush=True)
        table = curve_table(cache, source, indices, combined)
        records, next_grids = [], []
        for positions, grid in zip(fit_positions, grids):
            columns = np.searchsorted(combined, grid)
            scores = table[np.asarray(positions)][:, columns].mean(axis=0)
            best = min(range(len(grid)), key=lambda j: (
                scores[j], abs(np.log(grid[j])), grid[j]))
            scale = float(grid[best])
            records.append({
                "scale": scale,
                "fit_images": len(positions),
                "fit_absrel": float(scores[best]),
                "at_search_boundary": bool(
                    abs(scale - BOUNDS[0]) < 1e-10 or abs(scale - BOUNDS[1]) < 1e-10),
            })
            left, right = grid[max(0, best - 1)], grid[min(len(grid) - 1, best + 1)]
            next_grids.append(np.unique(np.r_[np.linspace(left, right, 17), scale, 1.0]))
        grids = next_grids
        print("  Fitted scales:", [round(r["scale"], 8) for r in records], flush=True)
    return records


def summarize(rows):
    result = {"images": len(rows)}
    for method in ["baseline", "calibrated"]:
        result[method] = {key: float(np.mean([r[f"{method}_{key}"] for r in rows]))
                          for key in ["absrel", "rmse_m", "delta1"]}
    result["absrel_change_percent"] = 100 * (
        result["calibrated"]["absrel"] / result["baseline"]["absrel"] - 1)
    return result


def load_folds(plan, indices):
    if not plan.get("scene_exclusivity_verified") or plan["n_folds"] != 5:
        raise ValueError("Expected verified five-fold scene grouping")
    image_folds = np.full(len(indices), -1, dtype=int)
    seen_scenes = set()
    if sorted(f["fold_id"] for f in plan["folds"]) != list(range(5)):
        raise ValueError("Invalid fold IDs")
    for fold in plan["folds"]:
        k = fold["fold_id"]
        held = np.asarray(fold["held_out_development_positions"], dtype=int)
        other = np.asarray(fold["other_folds_development_positions"], dtype=int)
        if not len(held) or len(set(held.tolist())) != len(held):
            raise ValueError("Empty or duplicated held-out positions")
        if set(held.tolist()) & set(other.tolist()) or sorted(held.tolist() + other.tolist()) != list(range(795)):
            raise ValueError("Invalid fit/held-out partition")
        if indices[held].tolist() != fold["held_out_nyu_indices_0based"]:
            raise ValueError("Fold indices differ from cached development indices")
        if indices[other].tolist() != fold["other_folds_nyu_indices_0based"]:
            raise ValueError("Fit indices differ from cached development indices")
        scenes = set(fold["scene_names"])
        if seen_scenes & scenes or np.any(image_folds[held] != -1):
            raise ValueError("Scenes or images overlap across folds")
        seen_scenes.update(scenes)
        image_folds[held] = k
    if np.any(image_folds < 0):
        raise ValueError("Unassigned development images")
    return image_folds


def main():
    import h5py
    from scipy.io import loadmat

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["cv", "freeze"], nargs="?", default="cv")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    if not (root / "part2_reproduction").is_dir():
        raise RuntimeError("Place script in proj3_team/part3_improvement/scripts/")
    data = Path("/data/disk1/shared/aiaa3201/project3_depth")
    dev = root / "part3_improvement/results/nyu_development/raw_predictions.h5"
    folds = root / "part3_improvement/results/scene_cv_5fold/folds.json"
    output = root / "part3_improvement/results/scene_cv_5fold/scale_absrel_v1"
    target = output / ("cross_validation" if args.mode == "cv" else "final_scale")
    if target.exists():
        raise RuntimeError(f"Refusing to replace existing output: {target}")
    if not dev.exists() or not folds.exists():
        raise FileNotFoundError("Need completed development cache and scene_cv_5fold/folds.json")
    split = loadmat(data / "splits.mat")
    official = split["trainNdxs"].reshape(-1).astype(np.int64) - 1
    test = split["testNdxs"].reshape(-1).astype(np.int64) - 1
    if len(official) != 795 or len(test) != 654 or set(official) & set(test):
        raise ValueError("Invalid official split")
    print("Hashing fixed development inputs...", flush=True)
    manifest = {"folds_sha256": digest(folds), "development_cache_sha256": digest(dev)}
    plan = json.loads(folds.read_text())
    image_folds = load_folds(plan, official)
    previous = None
    if args.mode == "freeze":
        previous = json.loads((output / "cross_validation/summary.json").read_text())
        if previous["protocol"] != SPEC or previous["inputs"] != manifest:
            raise RuntimeError("CV protocol or inputs changed; cannot freeze this experiment")
        if any(r["at_search_boundary"] for r in previous["folds"]):
            raise RuntimeError("CV optimum reached a search boundary; review on development data first")
    with h5py.File(dev, "r") as cache, h5py.File(data / "nyu_depth_v2_labeled.mat", "r") as source:
        if cache["depth_m"].shape != (795, 480, 640) or not cache["done"][:].all():
            raise ValueError("Incomplete development cache")
        if not np.array_equal(cache["nyu_index_0based"][:], official):
            raise ValueError("Unexpected development prediction ordering")
        if args.mode == "freeze":
            fit = search(cache, source, official, [np.arange(795)])[0]
            if fit["at_search_boundary"]:
                raise RuntimeError("Full-development optimum reached boundary; scale not frozen")
            target.mkdir(parents=True)
            result = {
                **fit, "status": "frozen before calibrated test evaluation",
                "fit_split": "All 795 official trainNdxs images; no test GT used",
                "protocol": SPEC, "inputs": manifest,
                "cv_summary_sha256": digest(output / "cross_validation/summary.json"),
                "application": "Multiply RAW depth by scale, then clip only during evaluation",
                "warning": "Full-development fit AbsRel is a fitting score, not held-out performance",
            }
            (target / "scale.json").write_text(json.dumps(result, indent=2))
            print(json.dumps(result, indent=2), flush=True)
            print("FROZEN: one scale fitted using all 795 development images. No test evaluation.", flush=True)
            return
        fitted = search(cache, source, official,
                        [np.flatnonzero(image_folds != k) for k in range(5)])
        rows = []
        for pos, index in enumerate(official):
            fold = int(image_folds[pos])
            scale = fitted[fold]["scale"]
            p, g = vectors(cache["depth_m"][pos], source["depths"][int(index)].T)
            base, calibrated = metrics(p, g, 1.0), metrics(p, g, scale)
            rows.append({
                "development_position": pos, "nyu_index_0based": int(index),
                "fold_id": fold, "scale": scale, "valid_pixels": len(p),
                **{f"baseline_{k}": v for k, v in base.items()},
                **{f"calibrated_{k}": v for k, v in calibrated.items()},
            })
    per_fold = [{"fold_id": k, **fitted[k],
                 "held_out": summarize([r for r in rows if r["fold_id"] == k])}
                for k in range(5)]
    summary = {
        "protocol": SPEC, "inputs": manifest,
        "folds": per_fold, "out_of_fold": summarize(rows),
        "test_evaluation": False,
        "scale_stability": {
            "minimum": min(f["scale"] for f in fitted),
            "maximum": max(f["scale"] for f in fitted),
            "mean_for_description_only": float(np.mean([f["scale"] for f in fitted])),
        },
        "final_scale": "Not fitted in cv mode. Use freeze mode after reviewing CV.",
    }
    target.mkdir(parents=True)
    with (target / "out_of_fold_per_image.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (target / "summary.json").write_text(json.dumps(summary, indent=2))
    print("\nFOLD SCALES:", [f["scale"] for f in fitted], flush=True)
    print("OUT-OF-FOLD RESULTS (all 795 images equally weighted):", flush=True)
    print(json.dumps(summary["out_of_fold"], indent=2), flush=True)
    if any(f["at_search_boundary"] for f in fitted):
        print("REVIEW: search boundary reached. Do not freeze/test yet.", flush=True)
    print("COMPLETE: five-fold CV only; final scale not fitted; no test evaluation.", flush=True)
    print("Saved to:", target, flush=True)


if __name__ == "__main__":
    main()
