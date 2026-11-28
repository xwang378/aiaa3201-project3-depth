"""Evaluate the frozen full-development residual refiner on 654 NYU test images.

Place beside fit_final_refiner.py. No model fitting or setting selection occurs.
Saves raw floating-point refined depths for later figures/application analysis.
"""
from pathlib import Path
import csv
import json
import time

import numpy as np

from evaluate_scene_cv_scale import verify_baseline
from fit_final_refiner import validate_selection
from scene_cv_absrel_scale import digest, metrics, vectors
from train_residual_refiner import CONFIG, CachedImages, atomic_json, make_model, summary


def validate_final(frozen, protocol, model_hash, protocol_hash):
    if frozen["fit_images"] != 795 or frozen["epochs"] != CONFIG["epochs"] or frozen["test_evaluation"]:
        raise ValueError("Expected a completed, not-yet-tested full-development freeze record")
    if frozen["model_sha256"] != model_hash or frozen["protocol_sha256"] != protocol_hash:
        raise ValueError("Final checkpoint or protocol changed after freezing")
    if protocol["fit_images"] != 795 or protocol["training_config"] != CONFIG:
        raise ValueError("Frozen training configuration differs from the implementation")
    if protocol["initial_scalar"] != frozen["initial_scalar"] or protocol["inference"] != frozen["inference"]:
        raise ValueError("Frozen inference settings or initial scalar are inconsistent")
    if not np.isfinite(frozen["initial_scalar"]) or frozen["initial_scalar"] <= 0:
        raise ValueError("Invalid frozen scalar")


def predict(model, rgb, raw, inference):
    import torch
    with torch.autocast(device_type="cuda", dtype=torch.float16):
        original, delta = model(rgb, raw)
        if inference["flip_fusion"]:
            _, other_delta = model(rgb.flip(-1), raw.flip(-1))
            delta = .5 * (delta + other_delta.flip(-1))
    strength = inference["residual_strength"]
    if not inference["flip_fusion"] and strength == 1:
        return original
    return raw.float() * model.initial_scale.float() * torch.exp(strength * delta.float())


def counts(rows, reference):
    differences = np.array([r[f"{reference}_absrel"] - r["refined_absrel"] for r in rows])
    return {"improved": int(np.sum(differences > 1e-12)),
            "worsened": int(np.sum(differences < -1e-12)),
            "unchanged": int(np.sum(np.abs(differences) <= 1e-12))}


def main():
    import h5py
    import torch
    from scipy.io import loadmat
    from torch.utils.data import DataLoader

    torch.set_num_threads(4)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    root = Path(__file__).resolve().parents[2]
    if not (root / "part2_reproduction").is_dir():
        raise RuntimeError("Place in proj3_team/part3_improvement/scripts/")
    results = root / "part3_improvement/results"
    experiment = results / "scene_cv_5fold/residual_refiner_v1"
    folder = experiment / "final_model"
    out = experiment / "test"
    if out.exists():
        raise RuntimeError(f"Refusing to overwrite complete/partial test output: {out}")
    frozen_path, protocol_path, model_path = folder / "frozen.json", folder / "protocol.json", folder / "model.pt"
    frozen = json.loads(frozen_path.read_text())
    protocol = json.loads(protocol_path.read_text())
    frozen_hash, protocol_hash, model_hash = digest(frozen_path), digest(protocol_path), digest(model_path)
    validate_final(frozen, protocol, model_hash, protocol_hash)
    cv_path = experiment / "summary.json"
    screen_path = experiment / "inference_screen_v1/summary.json"
    cv = json.loads(cv_path.read_text())
    screen = json.loads(screen_path.read_text())
    inference = validate_selection(cv, screen, digest(cv_path))
    if inference != frozen["inference"]:
        raise ValueError("Frozen settings differ from the development-only selection")
    if digest(cv_path) != protocol["refiner_cv_summary_sha256"]:
        raise ValueError("Refiner CV summary changed")
    if digest(screen_path) != protocol["inference_screen_sha256"]:
        raise ValueError("Development inference screen changed")
    if digest(Path(__file__).with_name("fit_final_refiner.py")) != protocol["final_training_code_sha256"]:
        raise ValueError("Final training implementation changed")
    print("Checking frozen model, development inputs and test cache...", flush=True)
    source_path = Path("/data/disk1/shared/aiaa3201/project3_depth/nyu_depth_v2_labeled.mat")
    observed = {
        "folds_sha256": digest(results / "scene_cv_5fold/folds.json"),
        "development_cache_sha256": digest(results / "nyu_development/raw_predictions.h5"),
        "scalar_cv_sha256": digest(results / "scene_cv_5fold/scale_absrel_v1/cross_validation/summary.json"),
        "nyu_labeled_sha256": digest(source_path),
        "training_code_sha256": digest(Path(__file__).with_name("train_residual_refiner.py")),
        "torch": torch.__version__, "numpy": np.__version__, "h5py": h5py.__version__,
        "gpu": torch.cuda.get_device_name(0),
    }
    if observed != protocol["development_manifest"]:
        raise ValueError("Data/code/environment changed since the final fit")
    scalar_path = results / "scene_cv_5fold/scale_absrel_v1/final_scale/scale.json"
    if digest(scalar_path) != protocol["initial_scalar_sha256"]:
        raise ValueError("Initial scalar file changed")
    scalar = float(frozen["initial_scalar"])
    if json.loads(scalar_path.read_text())["scale"] != scalar:
        raise ValueError("Incorrect scalar comparison")
    split = loadmat(source_path.parent / "splits.mat")
    test = split["testNdxs"].reshape(-1).astype(np.int64) - 1
    train = split["trainNdxs"].reshape(-1).astype(np.int64) - 1
    if len(test) != len(set(test.tolist())) or len(test) != 654:
        raise ValueError("Invalid official test split")
    if len(train) != 795 or set(train) & set(test):
        raise ValueError("Official split overlap")
    original = root / "part2_reproduction/results/nyu"
    raw_path = original / "predictions.h5"
    raw_hash = digest(raw_path)
    expected_baseline = json.loads((original / "summary.json").read_text())
    with (original / "per_image_metrics.csv").open() as stream:
        expected_rows = list(csv.DictReader(stream))
    scalar_test = json.loads((results / "scene_cv_5fold/scale_absrel_v1/test/test_summary.json").read_text())
    if scalar_test["scale"] != scalar or scalar_test["raw_test_predictions_sha256"] != raw_hash:
        raise ValueError("Scalar baseline refers to different predictions/parameters")
    with h5py.File(raw_path, "r") as raw_cache:
        if raw_cache["depth_m"].shape != (654, 480, 640):
            raise ValueError("Invalid raw test cache shape")
        if not np.array_equal(raw_cache["nyu_index_0based"][:], test):
            raise ValueError("Raw predictions do not match official test ordering")
    checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)
    if checkpoint["protocol"] != protocol or checkpoint["epochs"] != CONFIG["epochs"]:
        raise ValueError("Checkpoint does not match frozen protocol")
    model = make_model(scalar).cuda()
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    if not np.isclose(float(model.initial_scale), scalar, atol=1e-7, rtol=1e-7):
        raise ValueError("Checkpoint has an unexpected initial scalar")
    dataset = CachedImages(raw_path, source_path, test, np.arange(654))
    rows, timings = [], []
    out.mkdir(parents=True)
    print("Frozen inference:", inference, flush=True)
    print("Batch=1; warmup=3; raw original predictions are reused.", flush=True)
    try:
        warm = dataset[0]
        warm_rgb = warm["rgb"][None].cuda()
        warm_raw = warm["raw"][None].cuda()
        with torch.inference_mode():
            for _ in range(3):
                _ = predict(model, warm_rgb, warm_raw, inference)
        torch.cuda.synchronize()
        del warm, warm_rgb, warm_raw, _
        torch.cuda.reset_peak_memory_stats()
        loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0, pin_memory=True)
        with h5py.File(out / "predictions.h5", "w") as saved:
            depths = saved.create_dataset("depth_m", (654, 480, 640), dtype="f4",
                                          chunks=(1, 480, 640), compression="gzip", compression_opts=1)
            saved.create_dataset("nyu_index_0based", data=test)
            done = saved.create_dataset("done", data=np.zeros(654, dtype=bool))
            saved.attrs["complete"] = False
            saved.attrs["meaning"] = "Raw refined metric depth in meters; clipping only for evaluation"
            saved.attrs["frozen_model_sha256"] = model_hash
            saved.attrs["inference"] = json.dumps(inference)
            with torch.inference_mode():
                for batch in loader:
                    position, index = int(batch["position"][0]), int(batch["index"][0])
                    rgb, raw = batch["rgb"].cuda(non_blocking=True), batch["raw"].cuda(non_blocking=True)
                    torch.cuda.synchronize()
                    started = time.perf_counter()
                    refined = predict(model, rgb, raw, inference)
                    torch.cuda.synchronize()
                    timings.append(time.perf_counter() - started)
                    prediction = refined.float().cpu().numpy()[0, 0]
                    gt = batch["gt"].numpy()[0, 0]
                    p, g = vectors(batch["raw"].numpy()[0, 0], gt)
                    new, _ = vectors(prediction, gt)
                    values = {"baseline": metrics(p, g, 1.), "scalar": metrics(p, g, scalar),
                              "refined": metrics(new, g, 1.)}
                    rows.append({
                        "test_position": position, "nyu_index_0based": index,
                        "valid_pixels": len(p),
                        **{f"{method}_{key}": value for method, record in values.items()
                           for key, value in record.items()},
                        "absrel_improvement_vs_raw": values["baseline"]["absrel"] - values["refined"]["absrel"],
                        "absrel_improvement_vs_scalar": values["scalar"]["absrel"] - values["refined"]["absrel"],
                    })
                    depths[position] = prediction
                    done[position] = True
                    if (position + 1) % 100 == 0 or position == 653:
                        saved.flush()
                        print(f"Evaluated and saved {position + 1}/654", flush=True)
            differences = verify_baseline(rows, expected_baseline, expected_rows)
            result = summary(rows)
            for key in ["absrel", "rmse_m", "delta1"]:
                if not np.isclose(result["scalar"][key], scalar_test["calibrated"][key], atol=1e-7, rtol=1e-6):
                    raise ValueError(f"Existing scalar test metric mismatch: {key}")
            if not done[:].all() or len(rows) != 654:
                raise ValueError("Incomplete test output")
            for path, expected in [(model_path, model_hash), (frozen_path, frozen_hash),
                                   (protocol_path, protocol_hash), (raw_path, raw_hash)]:
                if digest(path) != expected:
                    raise ValueError("Frozen input changed during evaluation")
            saved.attrs["complete"] = True
    finally:
        dataset.close()
    seconds = np.array(timings)
    efficiency = {
        "scope": "Additional residual-refinement stage only; cached base depths, no UniDepthV2 loaded",
        "batch_size": 1, "warmups_excluded": 3, "precision": "FP16 autocast with FP32 depth fusion",
        "input_shape": [1, 3, 480, 640], "inference": inference,
        "mean_ms_per_image": float(seconds.mean() * 1000),
        "median_ms_per_image": float(np.median(seconds) * 1000),
        "p95_ms_per_image": float(np.percentile(seconds, 95) * 1000),
        "peak_gpu_allocated_mib": torch.cuda.max_memory_allocated() / 2 ** 20,
        "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
        "excludes": "Model/data loading, CPU I/O/metrics, host-GPU transfers, original-model inference",
        "note": "Peak allocated memory excludes other users/processes; this is not full-pipeline memory or latency",
    }
    final = {
        "experiment": "scene_cv_5fold/residual_refiner_v1", **result,
        "per_image_absrel_vs_raw": counts(rows, "baseline"),
        "per_image_absrel_vs_scalar": counts(rows, "scalar"),
        "fit_images": 795, "epochs": CONFIG["epochs"], "initial_scalar": scalar,
        "inference": inference, "baseline_verified": True, "scalar_baseline_verified": True,
        "largest_baseline_difference": differences,
        "frozen_model_sha256": model_hash, "frozen_record_sha256": frozen_hash,
        "protocol_sha256": protocol_hash, "raw_test_predictions_sha256": raw_hash,
        "refined_predictions_sha256": digest(out / "predictions.h5"),
        "efficiency": efficiency,
        "evaluation_protocol": {
            "crop": "[45:471,41:601]", "gt_range_m_exclusive": [0.001, 10],
            "prediction_clip_m": [0.001, 10], "aggregation": "Equal per-image averages over official 654 test images",
            "delta1": "max(pred/gt,gt/pred)<1.25", "test_scale_or_weight_fitting": False,
        },
        "history": "Global-scalar test results and cases were inspected during earlier development. "
                   "Residual weights and inference settings use development supervision/selection only; "
                   "they were frozen before this model's test. This is not a never-inspected benchmark.",
        "limitation": "Development base predictions use the current environment; test base predictions "
                      "use teammate cache. Four-image agreement was close but full identity was not established.",
    }
    ordered = sorted(rows, key=lambda r: r["refined_absrel"])
    selection = {
        "purpose": "Post-test visualization only, not model selection",
        "median_refined_absrel": ordered[len(ordered) // 2],
        "highest_refined_absrel": ordered[-3:][::-1],
        "largest_improvement_vs_raw": max(rows, key=lambda r: r["absrel_improvement_vs_raw"]),
        "largest_worsening_vs_raw": sorted(
            [r for r in rows if r["absrel_improvement_vs_raw"] < -1e-12],
            key=lambda r: r["absrel_improvement_vs_raw"]
        )[:3],
    }
    with (out / "test_per_image.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    atomic_json(selection, out / "case_selection.json")
    atomic_json(final, out / "test_summary.json")
    print("\nFINAL RESIDUAL REFINER TEST RESULTS (654 images)", flush=True)
    print(json.dumps(final, indent=2), flush=True)
    print("COMPLETE: frozen model tested; raw refined depths saved; no fitting or setting selection.", flush=True)
    print("Saved to:", out, flush=True)


if __name__ == "__main__":
    main()
