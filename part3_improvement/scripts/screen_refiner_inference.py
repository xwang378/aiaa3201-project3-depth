"""Development-only inference screening for the five trained residual refiners.

Install beside train_residual_refiner.py. Uses the fixed held-out fold of each
model. No retraining, Part 2 test cache, test GT evaluation, or checkpoint edits.
Flip augmentation applies to the REFINER on cached inputs, not to UniDepthV2.
"""
from pathlib import Path
import csv
import json

import numpy as np

from scene_cv_absrel_scale import digest, metrics, vectors
from train_residual_refiner import CONFIG, CachedImages, atomic_json, check_partition, make_model

VARIANTS = {
    "plain_r05": {"flip_fusion": False, "residual_strength": .5},
    "plain_r10": {"flip_fusion": False, "residual_strength": 1.0},
    "plain_r125": {"flip_fusion": False, "residual_strength": 1.25},
    "flip_r05": {"flip_fusion": True, "residual_strength": .5},
    "flip_r10": {"flip_fusion": True, "residual_strength": 1.0},
    "flip_r125": {"flip_fusion": True, "residual_strength": 1.25},
}
KEYS = ("absrel", "rmse_m", "delta1")


def aggregate(rows, method):
    return {key: float(np.mean([float(r[f"{method}_{key}"]) for r in rows])) for key in KEYS}


def select_variant(scores):
    """Primary AbsRel; exact ties prefer fewer forwards, then unit strength."""
    return min(scores, key=lambda name: (
        scores[name]["absrel"], 2 if VARIANTS[name]["flip_fusion"] else 1,
        abs(VARIANTS[name]["residual_strength"] - 1), name,
    ))


def compose_numpy(scalar_depth, residual, strength, flipped_residual=None):
    """Reference implementation for testing the inference formulas."""
    delta = residual if flipped_residual is None else .5 * (
        residual + np.flip(flipped_residual, axis=-1)
    )
    return scalar_depth * np.exp(strength * delta)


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
    results = root / "part3_improvement/results"
    experiment = results / "scene_cv_5fold/residual_refiner_v1"
    out = experiment / "inference_screen_v1"
    if out.exists():
        raise RuntimeError(f"Refusing to overwrite an existing screen: {out}")
    summary_path = experiment / "summary.json"
    previous = json.loads(summary_path.read_text())
    if previous["config"] != CONFIG or previous["test_evaluation"]:
        raise ValueError("Expected the unchanged completed development CV experiment")
    if previous["out_of_fold"]["images"] != 795 or len(previous["folds"]) != 5:
        raise ValueError("All five folds must be completed")
    folds_path = results / "scene_cv_5fold/folds.json"
    cache_path = results / "nyu_development/raw_predictions.h5"
    source_path = Path("/data/disk1/shared/aiaa3201/project3_depth/nyu_depth_v2_labeled.mat")
    print("Checking fixed development inputs/checkpoints...", flush=True)
    observed = {
        "folds_sha256": digest(folds_path),
        "development_cache_sha256": digest(cache_path),
        "scalar_cv_sha256": digest(results / "scene_cv_5fold/scale_absrel_v1/cross_validation/summary.json"),
        "nyu_labeled_sha256": digest(source_path),
        "training_code_sha256": digest(Path(__file__).with_name("train_residual_refiner.py")),
        "torch": torch.__version__, "numpy": np.__version__, "h5py": h5py.__version__,
        "gpu": torch.cuda.get_device_name(0),
    }
    if observed != previous["manifest"]:
        raise ValueError("Data/code/environment differs from the trained CV experiment")
    split = loadmat(source_path.parent / "splits.mat")
    indices = split["trainNdxs"].reshape(-1).astype(np.int64) - 1
    test_indices = split["testNdxs"].reshape(-1).astype(np.int64) - 1
    if len(indices) != 795 or len(test_indices) != 654 or set(indices) & set(test_indices):
        raise ValueError("Invalid official split")
    image_folds = check_partition(json.loads(folds_path.read_text()), indices)
    with h5py.File(cache_path, "r") as cache:
        if not cache["done"][:].all() or not np.array_equal(cache["nyu_index_0based"][:], indices):
            raise ValueError("Incomplete or reordered development cache")
    with (experiment / "out_of_fold_per_image.csv").open() as stream:
        original_rows = list(csv.DictReader(stream))
    reference = {int(r["development_position"]): r for r in original_rows}
    if len(reference) != 795 or len(original_rows) != 795 or set(reference) != set(range(795)):
        raise ValueError("Invalid original OOF CSV")
    models = {}
    for report in previous["folds"]:
        fold = int(report["fold_id"])
        if fold in models or fold not in range(5):
            raise ValueError("Invalid fold reports")
        path = experiment / f"fold_{fold}/model.pt"
        if digest(path) != report["model_sha256"]:
            raise ValueError("Model checkpoint changed")
        models[fold] = {"path": path, "report": report, "sha256": report["model_sha256"]}
    if set(models) != set(range(5)):
        raise ValueError("Expected five distinct model checkpoints")

    rows = []
    for fold in range(5):
        report = models[fold]["report"]
        initial_scale = float(report["initial_scale"])
        checkpoint = torch.load(models[fold]["path"], map_location="cpu", weights_only=False)
        if checkpoint["manifest"] != observed or checkpoint["config"] != CONFIG:
            raise ValueError("Checkpoint belongs to another training experiment")
        if checkpoint["fold"] != fold or checkpoint["epochs"] != CONFIG["epochs"]:
            raise ValueError("Wrong fold or checkpoint epoch")
        model = make_model(initial_scale).cuda()
        model.load_state_dict(checkpoint["state_dict"])
        model.eval()
        positions = np.flatnonzero(image_folds == fold)
        dataset = CachedImages(cache_path, source_path, indices, positions)
        loader = DataLoader(dataset, batch_size=CONFIG["batch_size"], shuffle=False,
                            num_workers=0, pin_memory=True)
        print(f"Fold {fold}: screening {len(positions)} held-out images...", flush=True)
        fold_rows = []
        try:
            with torch.inference_mode():
                for batch in loader:
                    rgb, raw = batch["rgb"].cuda(non_blocking=True), batch["raw"].cuda(non_blocking=True)
                    with torch.autocast(device_type="cuda", dtype=torch.float16):
                        original, delta = model(rgb, raw)
                        _, flipped_delta = model(rgb.flip(-1), raw.flip(-1))
                    fused_delta = .5 * (delta + flipped_delta.flip(-1))
                    scalar_depth = raw.float() * model.initial_scale.float()
                    predictions = {}
                    for name, variant in VARIANTS.items():
                        if name == "plain_r10":
                            pred = original
                        else:
                            selected_delta = fused_delta if variant["flip_fusion"] else delta
                            pred = scalar_depth * torch.exp(variant["residual_strength"] * selected_delta)
                        predictions[name] = pred.float().cpu().numpy()[:, 0]
                    original_raw = batch["raw"].numpy()[:, 0]
                    gt = batch["gt"].numpy()[:, 0]
                    for j in range(len(original_raw)):
                        position = int(batch["position"][j])
                        index = int(batch["index"][j])
                        p, g = vectors(original_raw[j], gt[j])
                        row = {"development_position": position, "nyu_index_0based": index,
                               "fold_id": fold, "scalar_scale": initial_scale, "valid_pixels": len(p)}
                        values = {"baseline": metrics(p, g, 1.), "scalar": metrics(p, g, initial_scale)}
                        for name, prediction in predictions.items():
                            adjusted, _ = vectors(prediction[j], gt[j])
                            values[name] = metrics(adjusted, g, 1.)
                        for name, record in values.items():
                            row.update({f"{name}_{key}": value for key, value in record.items()})
                        old = reference[position]
                        if int(old["nyu_index_0based"]) != index or int(old["fold_id"]) != fold:
                            raise ValueError("Screen row does not match the original OOF ordering")
                        for current, old_method in [("baseline", "baseline"), ("scalar", "scalar"),
                                                    ("plain_r10", "refined")]:
                            for key in KEYS:
                                if not np.isclose(row[f"{current}_{key}"], float(old[f"{old_method}_{key}"]),
                                                  atol=1e-7, rtol=1e-5):
                                    raise ValueError(f"Original OOF reproduction mismatch at image {position}: "
                                                     f"{current}/{key}")
                        fold_rows.append(row)
        finally:
            dataset.close()
        rows.extend(fold_rows)
        print(f"Fold {fold} done; plain AbsRel {aggregate(fold_rows, 'plain_r10')['absrel']:.6f}; "
              f"flip fusion {aggregate(fold_rows, 'flip_r10')['absrel']:.6f}", flush=True)
        del model, checkpoint
        torch.cuda.empty_cache()
    rows.sort(key=lambda r: r["development_position"])
    if [r["development_position"] for r in rows] != list(range(795)):
        raise ValueError("Need all 795 held-out images exactly once")
    scores = {name: aggregate(rows, name) for name in VARIANTS}
    selected = select_variant(scores)
    result = {
        "images": 795, "baseline": aggregate(rows, "baseline"), "scalar": aggregate(rows, "scalar"),
        "variants": {name: {**variant, **scores[name]} for name, variant in VARIANTS.items()},
        "selected_variant": selected, "selected_config": VARIANTS[selected],
        "selected_metrics": scores[selected],
        "absrel_reduction_vs_raw_percent": 100 * (
            1 - scores[selected]["absrel"] / aggregate(rows, "baseline")["absrel"]),
        "absrel_reduction_vs_plain_refiner_percent": 100 * (
            1 - scores[selected]["absrel"] / scores["plain_r10"]["absrel"]),
        "protocol": {
            "candidate_set": VARIANTS, "training": "Unchanged 12-epoch fold checkpoints",
            "flip": "Refiner-only; flip RGB and cached raw depth, then unflip log residual",
            "fusion": "Average the two aligned log residuals (geometric depth fusion)",
            "formula": "raw_depth * fold_scalar * exp(strength * selected_log_residual)",
            "selection": "Lowest merged-OOF AbsRel; exact ties prefer fewer forwards, then strength nearer 1",
            "aggregation": "All valid course-crop pixels; equal per-image means over 795 held-out images",
            "caution": "OOF labels select inference hyperparameters here; selected OOF is a development "
                       "selection score, not an unbiased nested-CV estimate",
        },
        "manifest": observed, "cv_summary_sha256": digest(summary_path),
        "screening_code_sha256": digest(Path(__file__)),
        "models_sha256": {str(k): models[k]["sha256"] for k in range(5)},
        "test_evaluation": False,
    }
    out.mkdir(parents=True)
    with (out / "out_of_fold_per_image.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    atomic_json(result, out / "summary.json")
    print("\nREFINER INFERENCE SCREEN (development only)", flush=True)
    for name in VARIANTS:
        score = scores[name]
        print(f"{name:12s} | AbsRel {score['absrel']:.8f} | "
              f"RMSE {score['rmse_m']:.6f} | delta1 {score['delta1']:.6f}", flush=True)
    print("Selected variant:", selected, flush=True)
    print("Selected metrics:", json.dumps(scores[selected]), flush=True)
    print("AbsRel reduction vs raw (%):", result["absrel_reduction_vs_raw_percent"], flush=True)
    print("Extra reduction vs plain refiner (%):", result["absrel_reduction_vs_plain_refiner_percent"], flush=True)
    print("COMPLETE: no retraining or test-set prediction/GT evaluation.", flush=True)
    print("Saved to:", out, flush=True)


if __name__ == "__main__":
    main()
