"""Evaluate a previously frozen global scale on all 654 NYU test predictions.

Place beside fit_nyu_scale.py in proj3_team/part3_improvement/scripts/.
The model is not run, and the scale is never fitted/selected here.
"""
from pathlib import Path
import csv
import json

import numpy as np

from fit_nyu_scale import file_hash, metrics, valid_vectors

METRICS = ("absrel", "rmse_m", "delta1")


def aggregate(rows, prefix):
    return {k: float(np.mean([row[f"{prefix}_{k}"] for row in rows]))
            for k in METRICS}


def verify_baseline(rows, expected_summary, expected_rows):
    """Require agreement with both the original per-image CSV and summary."""
    assert len(rows) == len(expected_rows) == 654
    largest_difference = {k: 0.0 for k in METRICS}
    expected_rows = sorted(expected_rows, key=lambda row: int(row["test_position"]))
    for row, expected in zip(rows, expected_rows):
        assert row["test_position"] == int(expected["test_position"])
        assert row["nyu_index_0based"] == int(expected["nyu_index_0based"])
        assert row["valid_pixels"] == int(expected["valid_pixels"])
        for key in METRICS:
            actual = row[f"baseline_{key}"]
            reference = float(expected[key])
            largest_difference[key] = max(largest_difference[key], abs(actual - reference))
            if not np.isclose(actual, reference, atol=1e-7, rtol=1e-6):
                raise RuntimeError(f"Baseline CSV mismatch at position "
                                   f"{row['test_position']}, {key}: {actual} vs {reference}. "
                                   "Inspect the protocol; do not refit scale on test data.")
    actual_summary = aggregate(rows, "baseline")
    for key in METRICS:
        if not np.isclose(actual_summary[key], expected_summary["metrics"][key],
                          atol=1e-7, rtol=1e-6):
            raise RuntimeError(f"Baseline summary mismatch: {key}")
    return largest_difference


def comparison_summary(rows):
    baseline = aggregate(rows, "baseline")
    calibrated = aggregate(rows, "calibrated")
    improvement = np.array([
        row["baseline_absrel"] - row["calibrated_absrel"] for row in rows
    ])
    return {
        "images": len(rows),
        "baseline": baseline,
        "calibrated": calibrated,
        "absrel_reduction_percent": 100 * (1 - calibrated["absrel"] / baseline["absrel"]),
        "rmse_reduction_percent": 100 * (1 - calibrated["rmse_m"] / baseline["rmse_m"]),
        "delta1_gain_percentage_points": 100 * (calibrated["delta1"] - baseline["delta1"]),
        "per_image_absrel": {
            "improved": int(np.sum(improvement > 1e-12)),
            "worsened": int(np.sum(improvement < -1e-12)),
            "unchanged": int(np.sum(np.abs(improvement) <= 1e-12)),
        },
    }


def main():
    import h5py
    from scipy.io import loadmat

    root = Path(__file__).resolve().parents[2]
    results = root / "part3_improvement/results"
    parameter_path = results / "scale_calibration/scale.json"
    frozen_hash = file_hash(parameter_path)
    parameters = json.loads(parameter_path.read_text())
    scale = float(parameters["scale"])
    assert np.isfinite(scale) and scale > 0
    assert file_hash(results / "nyu_development/split.json") == parameters["split_sha256"]
    print(f"Frozen scale from file: {scale:.12f}", flush=True)
    print(f"Frozen parameter SHA256: {frozen_hash}", flush=True)

    original = root / "part2_reproduction/results/nyu"
    cache_path = original / "predictions.h5"
    original_summary = json.loads((original / "summary.json").read_text())
    assert original_summary["images"] == 654
    with (original / "per_image_metrics.csv").open() as stream:
        original_rows = list(csv.DictReader(stream))
    out = results / "scale_test"
    out.mkdir(parents=True, exist_ok=True)
    outputs = [out / name for name in [
        "test_summary.json", "test_per_image.csv", "case_selection.json"
    ]]
    if any(path.exists() for path in outputs):
        raise RuntimeError("Test outputs already exist; refusing to overwrite. "
                           "Inspect the saved results instead of retuning on test data.")

    data = Path("/data/disk1/shared/aiaa3201/project3_depth")
    split = loadmat(data / "splits.mat")
    test_indices = split["testNdxs"].reshape(-1).astype(np.int64) - 1
    train_indices = split["trainNdxs"].reshape(-1).astype(np.int64) - 1
    assert len(test_indices) == len(set(test_indices.tolist())) == 654
    assert not set(test_indices.tolist()) & set(train_indices.tolist())

    rows = []
    with h5py.File(cache_path, "r") as predictions, h5py.File(
        data / "nyu_depth_v2_labeled.mat", "r"
    ) as source:
        assert predictions["depth_m"].shape == (654, 480, 640)
        assert np.array_equal(predictions["nyu_index_0based"][:], test_indices)
        for position, index in enumerate(test_indices):
            raw = predictions["depth_m"][position]
            gt = source["depths"][int(index)].T
            p, g = valid_vectors(raw, gt)
            base = metrics(p, g, 1.0)
            calibrated = metrics(p, g, scale)
            rows.append({
                "test_position": position,
                "nyu_index_0based": int(index),
                "valid_pixels": len(p),
                **{f"baseline_{k}": v for k, v in base.items()},
                **{f"calibrated_{k}": v for k, v in calibrated.items()},
                "absrel_improvement": base["absrel"] - calibrated["absrel"],
            })
            if (position + 1) % 100 == 0 or position == len(test_indices) - 1:
                print(f"Evaluated {position + 1}/654", flush=True)

    differences = verify_baseline(rows, original_summary, original_rows)
    print("Baseline verified against original CSV and summary.", flush=True)
    assert file_hash(parameter_path) == frozen_hash, "Frozen parameter file changed"
    summary = {
        **comparison_summary(rows),
        "scale": scale,
        "scale_source": "600 calibration images from official training split",
        "test_scale_fitting": False,
        "baseline_verified": True,
        "largest_per_image_baseline_difference": differences,
        "comparison": "Both methods use the same saved raw test predictions",
        "scale_parameter_sha256": frozen_hash,
        "raw_test_predictions_sha256": file_hash(cache_path),
        "protocol": {
            "crop": "[45:471,41:601]",
            "gt_valid_range_m": "0.001 < gt < 10",
            "prediction_clip_m": [0.001, 10],
            "aggregation": "Equal per-image averages over official 654 test images",
            "delta1": "max(pred/gt,gt/pred) < 1.25",
            "operation": "Multiply raw prediction by frozen scale, then clip for evaluation",
        },
        "limitation": "Calibration predictions use the current environment; test predictions "
                      "are the teammate's cache. Four-image cross-environment check was close, "
                      "but full numerical identity across environments was not established.",
    }
    ordered = sorted(rows, key=lambda row: row["calibrated_absrel"])
    selection = {
        "purpose": "Post-evaluation visualization only, never parameter selection",
        "median_calibrated_absrel": ordered[len(ordered) // 2],
        "highest_calibrated_absrel": ordered[-3:][::-1],
        "largest_absrel_worsening": sorted(
            [row for row in rows if row["absrel_improvement"] < -1e-12],
            key=lambda row: row["absrel_improvement"]
        )[:3],
    }
    with outputs[1].open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    outputs[2].write_text(json.dumps(selection, indent=2))
    outputs[0].write_text(json.dumps(summary, indent=2))
    print("\nTEST RESULTS (AbsRel/RMSE lower; delta1 higher is better)", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    print("COMPLETE: 654 test images evaluated with the unchanged frozen scale.", flush=True)
    print("Saved to:", out, flush=True)


if __name__ == "__main__":
    main()
