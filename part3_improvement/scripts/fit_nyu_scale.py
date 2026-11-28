"""Fit ONE global scale on calibration images; assess on validation only.

Install in proj3_team/part3_improvement/scripts/. This script never opens
Part 2 test predictions. Fitting approximates the course's clipped, equal-image
AbsRel objective with up to 4096 reproducibly sampled valid pixels per image.
Development reporting uses ALL valid pixels and the course crop.
"""
from pathlib import Path
import csv
import hashlib
import json
import sys

import numpy as np

LOW, HIGH = 0.001, 10.0
SAMPLE_SEED = 2027
PIXELS_PER_IMAGE = 4096
SCALE_BOUNDS = (0.25, 4.0)


def objective(scale, prediction, ground_truth, weight):
    p = np.clip(scale * prediction, LOW, HIGH)
    return float(np.sum(weight * np.abs(p - ground_truth) / ground_truth))


def fit_scale(prediction, ground_truth, weight):
    """Deterministic coarse-to-fine search; no validation input is accepted."""
    assert prediction.shape == ground_truth.shape == weight.shape
    assert np.isclose(weight.sum(), 1.0)
    assert np.all(prediction > 0) and np.isfinite(prediction).all()
    assert np.all((ground_truth > LOW) & (ground_truth < HIGH))
    assert np.all(weight > 0)
    scores = {}
    grid = np.geomspace(*SCALE_BOUNDS, 65)
    for level in range(4):
        for s in grid:
            s = float(s)
            if s not in scores:
                scores[s] = objective(s, prediction, ground_truth, weight)
        # Resolve exact ties toward the unchanged scale.
        best_index = min(range(len(grid)), key=lambda i: (
            scores[float(grid[i])], abs(np.log(float(grid[i])))
        ))
        if level < 3:
            left = grid[max(0, best_index - 1)]
            right = grid[min(len(grid) - 1, best_index + 1)]
            grid = np.unique(np.append(np.linspace(left, right, 17), grid[best_index]))
    scores[1.0] = objective(1.0, prediction, ground_truth, weight)
    best = min(scores, key=lambda s: (scores[s], abs(np.log(s))))
    return best, {
        "sampled_baseline_absrel": scores[1.0],
        "sampled_calibrated_absrel": scores[best],
        "objective_evaluations": len(scores),
        "at_search_boundary": bool(
            np.isclose(best, SCALE_BOUNDS[0], atol=1e-5, rtol=0)
            or np.isclose(best, SCALE_BOUNDS[1], atol=1e-5, rtol=0)
        ),
    }


def metrics(prediction, ground_truth, scale):
    p = np.clip(scale * prediction, LOW, HIGH)
    g = ground_truth
    return {
        "absrel": float(np.mean(np.abs(p - g) / g)),
        "rmse_m": float(np.sqrt(np.mean((p - g) ** 2))),
        "delta1": float(np.mean(np.maximum(p / g, g / p) < 1.25)),
    }


def valid_vectors(prediction, ground_truth):
    assert prediction.shape == ground_truth.shape == (480, 640)
    assert np.isfinite(prediction).all() and (prediction > 0).all()
    p = prediction[45:471, 41:601]
    g = ground_truth[45:471, 41:601]
    mask = np.isfinite(g) & (g > LOW) & (g < HIGH)
    assert mask.any(), "Image has no valid GT pixels"
    return p[mask].astype(np.float64), g[mask].astype(np.float64)


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    import h5py
    from scipy.io import loadmat

    root = Path(__file__).resolve().parents[2]
    dev = root / "part3_improvement/results/nyu_development"
    out = root / "part3_improvement/results/scale_calibration"
    out.mkdir(parents=True, exist_ok=True)
    outputs = [out / n for n in [
        "scale.json", "development_summary.json", "development_per_image.csv"
    ]]
    if any(p.exists() for p in outputs):
        raise RuntimeError("Calibration outputs already exist; refusing to overwrite. "
                           "Inspect existing files before another experiment.")
    split_path = dev / "split.json"
    split = json.loads(split_path.read_text())
    calibration = np.array(split["calibration_positions"], dtype=int)
    validation = np.array(split["validation_positions"], dtype=int)
    assert len(calibration) == len(set(calibration.tolist())) == 600
    assert len(validation) == len(set(validation.tolist())) == 195
    assert set(calibration.tolist()).isdisjoint(validation.tolist())
    assert set(calibration.tolist()) | set(validation.tolist()) == set(range(795))
    data = Path("/data/disk1/shared/aiaa3201/project3_depth")
    official = loadmat(data / "splits.mat")
    official_train = official["trainNdxs"].reshape(-1).astype(np.int64) - 1
    official_test = official["testNdxs"].reshape(-1).astype(np.int64) - 1
    cache_path = dev / "raw_predictions.h5"
    rng = np.random.default_rng(SAMPLE_SEED)
    ps, gs, ws = [], [], []
    rows = []
    with h5py.File(cache_path, "r") as cache, h5py.File(
        data / "nyu_depth_v2_labeled.mat", "r"
    ) as src:
        assert cache["done"][:].all(), "Development cache is incomplete"
        indices = cache["nyu_index_0based"][:]
        assert np.array_equal(indices, official_train)
        assert not set(indices.tolist()) & set(official_test.tolist())
        assert indices[calibration].tolist() == split["calibration_nyu_indices_0based"]
        assert indices[validation].tolist() == split["validation_nyu_indices_0based"]
        provenance = json.loads(cache.attrs["provenance"])
        print("Sampling CALIBRATION pixels only (600 images)...", flush=True)
        for count, pos in enumerate(calibration, 1):
            p, g = valid_vectors(cache["depth_m"][int(pos)],
                                 src["depths"][int(indices[pos])].T)
            n = min(PIXELS_PER_IMAGE, len(p))
            selected = rng.choice(len(p), size=n, replace=False)
            ps.append(p[selected])
            gs.append(g[selected])
            ws.append(np.full(n, 1.0 / (len(calibration) * n)))
            if count % 100 == 0:
                print(f"Sampled {count}/600", flush=True)
        sampled_pixels = sum(len(a) for a in ps)
        p_fit, g_fit, w_fit = map(np.concatenate, [ps, gs, ws])
        del ps, gs, ws
        print(f"Fitting one scale from {sampled_pixels} sampled pixels...", flush=True)
        scale, fit_info = fit_scale(p_fit, g_fit, w_fit)
        del p_fit, g_fit, w_fit
        print(f"FITTED SCALE = {scale:.8f}", flush=True)
        print("Scale fixed. Evaluating all valid development pixels...", flush=True)
        cal_positions = set(calibration.tolist())
        for pos, index in enumerate(indices):
            p, g = valid_vectors(cache["depth_m"][pos], src["depths"][int(index)].T)
            base = metrics(p, g, 1.0)
            calibrated = metrics(p, g, scale)
            row = {
                "development_position": pos,
                "nyu_index_0based": int(index),
                "split": "calibration" if pos in cal_positions else "validation",
                "valid_pixels": len(p),
                **{f"baseline_{k}": v for k, v in base.items()},
                **{f"calibrated_{k}": v for k, v in calibrated.items()},
            }
            rows.append(row)
            if (pos + 1) % 100 == 0:
                print(f"Evaluated {pos + 1}/795", flush=True)

    summary = {}
    for group in ["calibration", "validation"]:
        group_rows = [r for r in rows if r["split"] == group]
        entry = {"images": len(group_rows)}
        for method in ["baseline", "calibrated"]:
            entry[method] = {
                k: float(np.mean([r[f"{method}_{k}"] for r in group_rows]))
                for k in ["absrel", "rmse_m", "delta1"]
            }
        entry["absrel_change_percent"] = 100 * (
            entry["calibrated"]["absrel"] / entry["baseline"]["absrel"] - 1
        )
        summary[group] = entry
    parameters = {
        "scale": float(scale),
        "application": "clip(scale * raw_depth_m, 0.001, 10) for evaluation only",
        "fit_split": "600 fixed calibration images from official trainNdxs",
        "validation_usage": "Reporting only; not used to fit or select scale",
        "test_usage": "No test predictions/GT read; parameter fixed before first test",
        "fit_objective": "Approximate equal-image clipped AbsRel using sampled valid pixels",
        "fit_pixel_seed": SAMPLE_SEED,
        "max_fit_pixels_per_image": PIXELS_PER_IMAGE,
        "sampled_pixels": sampled_pixels,
        "scale_bounds": list(SCALE_BOUNDS),
        "search": "65-point geometric grid, followed by three local 17-point refinements",
        "development_reporting": "Full valid crop; equal per-image averages",
        "crop": "[45:471,41:601]",
        "gt_valid_range_m": [LOW, HIGH],
        "gt_range_endpoints": "exclusive",
        "delta1_threshold": "max(pred/gt, gt/pred) < 1.25",
        "split_sha256": file_hash(split_path),
        "development_predictions_sha256": file_hash(cache_path),
        "development_provenance": provenance,
        **fit_info,
    }
    with outputs[2].open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    outputs[1].write_text(json.dumps(summary, indent=2))
    outputs[0].write_text(json.dumps(parameters, indent=2))
    print("\nDEVELOPMENT RESULTS (AbsRel/RMSE lower; delta1 higher is better)", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    print(f"Frozen scale: {scale:.8f}", flush=True)
    if fit_info["at_search_boundary"]:
        print("NOTE: fitted scale is at search boundary; review before testing.", flush=True)
    print("COMPLETE: calibration and validation only; no test evaluation.", flush=True)
    print("Saved to:", out, flush=True)


if __name__ == "__main__":
    main()
