"""Test the ONE final scale refitted on all 795 development images after scene CV.

Place beside scene_cv_absrel_scale.py in proj3_team/part3_improvement/scripts/.
No fitting or model inference takes place. Older pilot results are preserved.
"""
from pathlib import Path
import csv
import json

import numpy as np

from scene_cv_absrel_scale import SPEC, digest, load_folds, metrics, vectors

KEYS = ("absrel", "rmse_m", "delta1")


def validate_frozen(parameters, cv, manifest, cv_hash):
    scale = float(parameters["scale"])
    if not np.isfinite(scale) or not SPEC["scale_bounds"][0] < scale < SPEC["scale_bounds"][1]:
        raise ValueError("Expected a finite, non-boundary scale under the fixed protocol")
    if parameters.get("fit_images") != 795 or parameters.get("at_search_boundary") is not False:
        raise ValueError("Expected a final 795-image refit, not one fold or a pilot scale")
    if parameters.get("protocol") != SPEC or cv.get("protocol") != SPEC:
        raise ValueError("Frozen/CV protocol differs from the scene-CV implementation")
    if parameters.get("inputs") != manifest or cv.get("inputs") != manifest:
        raise ValueError("Development inputs differ from the fixed CV experiment")
    if parameters.get("cv_summary_sha256") != cv_hash:
        raise ValueError("Cross-validation summary changed after freezing")
    if len(cv["folds"]) != 5 or sorted(f["fold_id"] for f in cv["folds"]) != list(range(5)):
        raise ValueError("Expected all five completed CV folds")
    if any(f.get("at_search_boundary") is not False for f in cv["folds"]):
        raise ValueError("Cross-validation has an unresolved search boundary")
    if cv["out_of_fold"]["images"] != 795 or cv.get("test_evaluation") is not False:
        raise ValueError("Expected a development-only 795-image OOF summary")
    return scale


def aggregate(rows, method):
    return {key: float(np.mean([row[f"{method}_{key}"] for row in rows])) for key in KEYS}


def verify_baseline(rows, expected_summary, expected_rows):
    if len(rows) != 654 or len(expected_rows) != 654 or expected_summary["images"] != 654:
        raise ValueError("Expected exactly 654 baseline records")
    expected = sorted(expected_rows, key=lambda row: int(row["test_position"]))
    differences = {key: 0.0 for key in KEYS}
    for position, (row, reference) in enumerate(zip(rows, expected)):
        if row["test_position"] != position or int(reference["test_position"]) != position:
            raise ValueError("Duplicated or reordered test position")
        if row["nyu_index_0based"] != int(reference["nyu_index_0based"]):
            raise ValueError(f"Original CSV index mismatch at position {position}")
        if row["valid_pixels"] != int(reference["valid_pixels"]):
            raise ValueError(f"Original CSV valid mask mismatch at position {position}")
        for key in KEYS:
            actual = row[f"baseline_{key}"]
            old = float(reference[key])
            differences[key] = max(differences[key], abs(actual - old))
            if not np.isclose(actual, old, atol=1e-7, rtol=1e-6):
                raise ValueError(f"Original CSV metric mismatch at position {position}: {key}")
    baseline = aggregate(rows, "baseline")
    for key in KEYS:
        if not np.isclose(baseline[key], expected_summary["metrics"][key], atol=1e-7, rtol=1e-6):
            raise ValueError(f"Original summary mismatch: {key}")
    return differences


def summarize(rows):
    baseline, calibrated = aggregate(rows, "baseline"), aggregate(rows, "calibrated")
    changes = np.array([r["absrel_improvement"] for r in rows])
    return {
        "images": len(rows), "baseline": baseline, "calibrated": calibrated,
        "absrel_reduction_percent": 100 * (1 - calibrated["absrel"] / baseline["absrel"]),
        "rmse_reduction_percent": 100 * (1 - calibrated["rmse_m"] / baseline["rmse_m"]),
        "delta1_gain_percentage_points": 100 * (calibrated["delta1"] - baseline["delta1"]),
        "per_image_absrel": {
            "improved": int(np.sum(changes > 1e-12)),
            "worsened": int(np.sum(changes < -1e-12)),
            "unchanged": int(np.sum(np.abs(changes) <= 1e-12)),
        },
    }


def main():
    import h5py
    from scipy.io import loadmat

    root = Path(__file__).resolve().parents[2]
    if not (root / "part2_reproduction").is_dir():
        raise RuntimeError("Place this script in proj3_team/part3_improvement/scripts/")
    results = root / "part3_improvement/results"
    experiment = results / "scene_cv_5fold/scale_absrel_v1"
    frozen_path = experiment / "final_scale/scale.json"
    cv_path = experiment / "cross_validation/summary.json"
    folds_path = results / "scene_cv_5fold/folds.json"
    development_path = results / "nyu_development/raw_predictions.h5"
    out = experiment / "test"
    if out.exists():
        raise RuntimeError(f"Refusing to overwrite completed/partial test output: {out}")
    frozen_hash = digest(frozen_path)
    parameters = json.loads(frozen_path.read_text())
    cv = json.loads(cv_path.read_text())
    print("Checking frozen protocol and development input hashes...", flush=True)
    manifest = {"folds_sha256": digest(folds_path),
                "development_cache_sha256": digest(development_path)}
    cv_hash = digest(cv_path)
    scale = validate_frozen(parameters, cv, manifest, cv_hash)
    print("Final scale from final_scale/scale.json:", repr(scale), flush=True)
    print("Fit images: 795; pixel sampling: False; no test fitting.", flush=True)

    data = Path("/data/disk1/shared/aiaa3201/project3_depth")
    split = loadmat(data / "splits.mat")
    train = split["trainNdxs"].reshape(-1).astype(np.int64) - 1
    test = split["testNdxs"].reshape(-1).astype(np.int64) - 1
    if len(train) != len(set(train.tolist())) or len(train) != 795:
        raise ValueError("Invalid official training indices")
    if len(test) != len(set(test.tolist())) or len(test) != 654 or set(train) & set(test):
        raise ValueError("Invalid official test indices")
    load_folds(json.loads(folds_path.read_text()), train)
    with h5py.File(development_path, "r") as dev:
        if not dev["done"][:].all() or not np.array_equal(dev["nyu_index_0based"][:], train):
            raise ValueError("Development cache is incomplete or reordered")

    original = root / "part2_reproduction/results/nyu"
    cache_path = original / "predictions.h5"
    original_summary = json.loads((original / "summary.json").read_text())
    with (original / "per_image_metrics.csv").open() as stream:
        original_rows = list(csv.DictReader(stream))
    test_cache_hash = digest(cache_path)
    rows = []
    with h5py.File(cache_path, "r") as predictions, h5py.File(
        data / "nyu_depth_v2_labeled.mat", "r"
    ) as source:
        if predictions["depth_m"].shape != (654, 480, 640):
            raise ValueError("Unexpected saved test prediction shape")
        if not np.array_equal(predictions["nyu_index_0based"][:], test):
            raise ValueError("Saved predictions do not match the official test ordering")
        for position, index in enumerate(test):
            p, g = vectors(predictions["depth_m"][position], source["depths"][int(index)].T)
            base, adjusted = metrics(p, g, 1.0), metrics(p, g, scale)
            rows.append({
                "test_position": position, "nyu_index_0based": int(index),
                "valid_pixels": len(p),
                **{f"baseline_{key}": value for key, value in base.items()},
                **{f"calibrated_{key}": value for key, value in adjusted.items()},
                "absrel_improvement": base["absrel"] - adjusted["absrel"],
            })
            if (position + 1) % 100 == 0 or position == 653:
                print(f"Evaluated {position + 1}/654", flush=True)
    differences = verify_baseline(rows, original_summary, original_rows)
    print("Baseline verified against teammate CSV and summary.", flush=True)
    if digest(frozen_path) != frozen_hash or digest(cv_path) != cv_hash:
        raise RuntimeError("Frozen parameter or CV summary changed during evaluation")
    if digest(cache_path) != test_cache_hash:
        raise RuntimeError("Test predictions changed during evaluation")
    summary = {
        "experiment": "scene_cv_5fold/scale_absrel_v1",
        **summarize(rows), "scale": scale, "fit_images": 795,
        "scale_source": "Full-development refit under fixed scene-grouped CV protocol",
        "test_scale_fitting": False, "baseline_verified": True,
        "largest_per_image_baseline_difference": differences,
        "comparison": "Both methods use the same teammate raw test predictions",
        "test_protocol": {
            "crop": "[45:471,41:601]", "gt_range_m_exclusive": [0.001, 10],
            "prediction_clip_m": [0.001, 10],
            "operation": "Multiply raw metric depth by the final scale, THEN clip",
            "aggregation": "Equal per-image mean over the official 654 test images",
            "delta1": "max(pred/gt,gt/pred)<1.25",
        },
        "calibration_protocol": parameters["protocol"],
        "inputs": manifest,
        "final_scale_sha256": frozen_hash,
        "cv_summary_sha256": cv_hash,
        "raw_test_predictions_sha256": test_cache_hash,
        "history": "An earlier image-random-split pilot was already evaluated on test. "
                   "Scene grouping was introduced in a later protocol revision. "
                   "This is evaluation of its newly frozen final parameter, not a claim "
                   "that the test benchmark was never previously inspected.",
        "limitation": "Development predictions use the current environment; test predictions "
                      "use the teammate cache. Four-image comparison was close, but full "
                      "numerical identity across the environments was not established.",
    }
    ordered = sorted(rows, key=lambda r: r["calibrated_absrel"])
    selection = {
        "purpose": "Post-test qualitative analysis only; no scale selection",
        "median_calibrated_absrel": ordered[len(ordered) // 2],
        "highest_calibrated_absrel": ordered[-3:][::-1],
        "largest_absrel_improvement": max(rows, key=lambda r: r["absrel_improvement"]),
        "largest_absrel_worsening": sorted(
            [r for r in rows if r["absrel_improvement"] < -1e-12],
            key=lambda r: r["absrel_improvement"]
        )[:3],
    }
    out.mkdir(parents=True)
    with (out / "test_per_image.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (out / "case_selection.json").write_text(json.dumps(selection, indent=2))
    (out / "test_summary.json").write_text(json.dumps(summary, indent=2))
    print("\nSCENE-CV FINAL TEST RESULTS (654 images)", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    print("COMPLETE: final full-development scale tested without refitting.", flush=True)
    print("Saved to:", out, flush=True)


if __name__ == "__main__":
    main()
