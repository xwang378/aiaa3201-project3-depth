"""Development-only full-pipeline flip experiment. Modes: cache, screen.

Install beside train_residual_refiner.py. Cache mode runs UniDepthV2 on the
795 FLIPPED development RGBs and aligns depths to the original orientation.
Screen mode reuses the trained fold refiners on their held-out scenes only.
No model training, test prediction access, or test GT evaluation occurs.
"""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import os
import sys

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("WANDB_MODE", "disabled")
import numpy as np

from scene_cv_absrel_scale import digest, metrics, vectors
from train_residual_refiner import CONFIG, CachedImages, atomic_json, check_partition, make_model

CANDIDATES = {
    "current_refiner": {"base_forwards": 1, "refiner_forwards": 2},
    "raw_flip_scalar": {"base_forwards": 2, "refiner_forwards": 0},
    "raw_flip_then_refiner": {"base_forwards": 2, "refiner_forwards": 2},
    "full_orientation_fusion": {"base_forwards": 2, "refiner_forwards": 2},
    "mix_current_full": {"base_forwards": 2, "refiner_forwards": 3},
}
KEYS = ("absrel", "rmse_m", "delta1")


def aggregate(rows, name):
    return {k: float(np.mean([float(r[f"{name}_{k}"]) for r in rows])) for k in KEYS}


def select_best(scores):
    return min(scores, key=lambda name: (
        scores[name]["absrel"], CANDIDATES[name]["base_forwards"],
        CANDIDATES[name]["refiner_forwards"], name,
    ))


def reference_compositions(raw, flipped_aligned, scale, delta, delta_cached_flip,
                           delta_true_flip, delta_fused, delta_fused_flip):
    """NumPy formulas; supplied flip residuals are already aligned here."""
    gm = lambda a, b: np.exp(.5 * (np.log(a) + np.log(b)))
    current = raw * scale * np.exp(.5 * (delta + delta_cached_flip))
    fused_raw = gm(raw, flipped_aligned)
    full = gm(raw * scale * np.exp(delta), flipped_aligned * scale * np.exp(delta_true_flip))
    return {
        "current_refiner": current,
        "raw_flip_scalar": fused_raw * scale,
        "raw_flip_then_refiner": fused_raw * scale * np.exp(.5 * (delta_fused + delta_fused_flip)),
        "full_orientation_fusion": full,
        "mix_current_full": gm(current, full),
    }


def context(root):
    import h5py
    import torch
    from scipy.io import loadmat
    results = root / "part3_improvement/results"
    experiment = results / "scene_cv_5fold/residual_refiner_v1"
    cv_path = experiment / "summary.json"
    cv = json.loads(cv_path.read_text())
    screen_path = experiment / "inference_screen_v1/summary.json"
    screen = json.loads(screen_path.read_text())
    if cv["config"] != CONFIG or cv["test_evaluation"] or cv["out_of_fold"]["images"] != 795:
        raise ValueError("Expected unchanged development-only refiner CV")
    if screen["selected_variant"] != "flip_r10" or screen["test_evaluation"]:
        raise ValueError("This follow-up is specified relative to the selected flip_r10 candidate")
    if screen["cv_summary_sha256"] != digest(cv_path):
        raise ValueError("CV summary changed after the earlier inference screen")
    source = Path("/data/disk1/shared/aiaa3201/project3_depth/nyu_depth_v2_labeled.mat")
    folds_path = results / "scene_cv_5fold/folds.json"
    cache = results / "nyu_development/raw_predictions.h5"
    print("Checking unchanged development inputs...", flush=True)
    observed = {
        "folds_sha256": digest(folds_path), "development_cache_sha256": digest(cache),
        "scalar_cv_sha256": digest(results / "scene_cv_5fold/scale_absrel_v1/cross_validation/summary.json"),
        "nyu_labeled_sha256": digest(source),
        "training_code_sha256": digest(Path(__file__).with_name("train_residual_refiner.py")),
        "torch": torch.__version__, "numpy": np.__version__, "h5py": h5py.__version__,
        "gpu": torch.cuda.get_device_name(0),
    }
    if observed != cv["manifest"] or observed != screen["manifest"]:
        raise ValueError("Development data/code/environment differs from the trained experiment")
    split = loadmat(source.parent / "splits.mat")
    indices = split["trainNdxs"].reshape(-1).astype(np.int64) - 1
    test = split["testNdxs"].reshape(-1).astype(np.int64) - 1
    if len(indices) != 795 or len(test) != 654 or set(indices) & set(test):
        raise ValueError("Invalid official split")
    image_folds = check_partition(json.loads(folds_path.read_text()), indices)
    with h5py.File(cache, "r") as saved:
        if not saved["done"][:].all() or not np.array_equal(saved["nyu_index_0based"][:], indices):
            raise ValueError("Development predictions are incomplete/reordered")
        base_provenance = json.loads(saved.attrs["provenance"])
    return {"root": root, "results": results, "experiment": experiment,
            "source": source, "cache": cache, "indices": indices, "image_folds": image_folds,
            "cv": cv, "screen": screen, "manifest": observed, "base_provenance": base_provenance,
            "flip_cache": results / "nyu_development_flip/raw_predictions.h5"}


def cache_flipped(c):
    import h5py
    import torch
    weights = Path("/data/disk1/shared/aiaa3201/checkpoints/unidepth_v2_vits14")
    model_source = c["root"] / "third_party/UniDepth"
    hashes = {str(p.relative_to(weights)): digest(p) for p in sorted(weights.rglob("*"))
              if p.is_file() and p.suffix in {".json", ".safetensors", ".bin", ".pth", ".pt"}}
    if not hashes or hashes != c["base_provenance"]["checkpoint_sha256"]:
        raise ValueError("Base checkpoint differs from the original development cache")
    source_hash = hashlib.sha256()
    for p in sorted((model_source / "unidepth").rglob("*.py")):
        source_hash.update(str(p.relative_to(model_source)).encode())
        source_hash.update(p.read_bytes())
    if source_hash.hexdigest() != c["base_provenance"]["model_source_sha256"]:
        raise ValueError("Base model source changed")
    provenance = {"development_manifest": c["manifest"], "checkpoint_sha256": hashes,
                  "base_source_sha256": source_hash.hexdigest(), "aligned_to_original_rgb": True,
                  "processing": "RGB-only infer on horizontal flip; unflip raw depth; same default preprocessing",
                  "code_sha256": digest(Path(__file__))}
    path = c["flip_cache"]
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "a") as saved:
        if "depth_m" not in saved:
            if len(saved):
                raise ValueError("Incomplete flip-cache setup; inspect before retrying")
            saved.create_dataset("depth_m", (795, 480, 640), dtype="f4", chunks=(1, 480, 640),
                                 compression="gzip", compression_opts=1)
            saved.create_dataset("nyu_index_0based", data=c["indices"])
            saved.create_dataset("done", data=np.zeros(795, dtype=bool))
            saved.attrs["provenance"] = json.dumps(provenance, sort_keys=True)
            saved.flush()
        if json.loads(saved.attrs["provenance"]) != provenance:
            raise ValueError("Flip-cache provenance differs; do not mix prediction runs")
        if saved["depth_m"].shape != (795, 480, 640) or not np.array_equal(saved["nyu_index_0based"][:], c["indices"]):
            raise ValueError("Incorrect flip-cache dimensions/indices")
        pending = np.flatnonzero(~saved["done"][:])
        print(f"Flipped development predictions already saved: {795 - len(pending)}/795", flush=True)
        if len(pending):
            sys.path.insert(0, str(model_source))
            from unidepth.models import UniDepthV2
            model = UniDepthV2.from_pretrained(str(weights), local_files_only=True).cuda().eval()
            with h5py.File(c["source"], "r") as source, h5py.File(c["cache"], "r") as original:
                first_rgb = source["images"][int(c["indices"][0])].transpose(2, 1, 0).copy()
                x = torch.from_numpy(first_rgb).permute(2, 0, 1).cuda()
                with torch.inference_mode():
                    normal = model.infer(x)["depth"].float().squeeze().cpu().numpy()
                reference = original["depth_m"][0]
                relative = float(np.mean(np.abs(normal - reference) / np.maximum(reference, .001)))
                print("Original-orientation reproduction mean relative difference:", relative, flush=True)
                if normal.shape != (480, 640) or not np.isfinite(normal).all() or relative > .005:
                    raise ValueError("Original inference does not sufficiently reproduce the cached profile")
                saved.attrs["normal_reproduction_mean_relative_difference"] = relative
                for count, pos in enumerate(pending, 1):
                    pos = int(pos)
                    rgb = source["images"][int(c["indices"][pos])].transpose(2, 1, 0).copy()
                    x = torch.from_numpy(rgb).permute(2, 0, 1).cuda()
                    with torch.inference_mode():
                        depth = model.infer(x.flip(-1))["depth"].float().squeeze().cpu().numpy()
                    depth = np.flip(depth, axis=1).copy()
                    if depth.shape != (480, 640) or not np.isfinite(depth).all() or not (depth > 0).all():
                        raise ValueError("Invalid flipped prediction")
                    saved["depth_m"][pos] = depth
                    saved.flush()
                    saved["done"][pos] = True
                    saved.flush()
                    if count == 1 or count % 50 == 0 or count == len(pending):
                        print(f"Saved flipped development {795 - len(pending) + count}/795", flush=True)
        if not saved["done"][:].all():
            raise ValueError("Incomplete flip cache")
    print("COMPLETE: all 795 flipped development predictions saved; no test predictions.", flush=True)
    print("Saved to:", path, flush=True)


def screen(c):
    import h5py
    import torch
    from torch.utils.data import DataLoader
    out = c["experiment"] / "full_flip_screen_v1"
    if out.exists():
        raise ValueError("Full-flip screen already exists; refusing to overwrite")
    with (c["experiment"] / "inference_screen_v1/out_of_fold_per_image.csv").open() as stream:
        reference = {int(r["development_position"]): r for r in csv.DictReader(stream)}
    if set(reference) != set(range(795)):
        raise ValueError("Original inference-screen CSV is incomplete")
    reports = {int(f["fold_id"]): f for f in c["cv"]["folds"]}
    if set(reports) != set(range(5)):
        raise ValueError("Expected all five trained folds")
    rows = []
    with h5py.File(c["flip_cache"], "r") as flipped:
        if not flipped["done"][:].all() or not np.array_equal(flipped["nyu_index_0based"][:], c["indices"]):
            raise ValueError("Need all 795 correctly aligned flipped predictions")
        provenance = json.loads(flipped.attrs["provenance"])
        if provenance["development_manifest"] != c["manifest"] or not provenance["aligned_to_original_rgb"]:
            raise ValueError("Flip cache belongs to another development experiment")
        if provenance["code_sha256"] != digest(Path(__file__)):
            raise ValueError("Experiment code changed after caching")
        for fold in range(5):
            report = reports[fold]
            path = c["experiment"] / f"fold_{fold}/model.pt"
            if digest(path) != report["model_sha256"]:
                raise ValueError("A trained fold checkpoint changed")
            checkpoint = torch.load(path, map_location="cpu", weights_only=False)
            if checkpoint["manifest"] != c["manifest"] or checkpoint["config"] != CONFIG or checkpoint["fold"] != fold:
                raise ValueError("Checkpoint belongs to another fold/protocol")
            model = make_model(report["initial_scale"]).cuda()
            model.load_state_dict(checkpoint["state_dict"])
            model.eval()
            dataset = CachedImages(c["cache"], c["source"], c["indices"], np.flatnonzero(c["image_folds"] == fold))
            loader = DataLoader(dataset, batch_size=CONFIG["batch_size"], shuffle=False, num_workers=0, pin_memory=True)
            print(f"Fold {fold}: evaluating full-pipeline flip candidates...", flush=True)
            try:
                with torch.inference_mode():
                    for batch in loader:
                        rgb, raw = batch["rgb"].cuda(non_blocking=True), batch["raw"].cuda(non_blocking=True)
                        positions = [int(p) for p in batch["position"]]
                        flip_raw = torch.from_numpy(np.stack([flipped["depth_m"][p] for p in positions])[:, None]).cuda()
                        fused_raw = torch.exp(.5 * (raw.log() + flip_raw.log()))
                        with torch.autocast(device_type="cuda", dtype=torch.float16):
                            orig_pred, delta = model(rgb, raw)
                            _, cached_flip_delta = model(rgb.flip(-1), raw.flip(-1))
                            true_flip_pred, _ = model(rgb.flip(-1), flip_raw.flip(-1))
                            _, fused_delta = model(rgb, fused_raw)
                            _, fused_flip_delta = model(rgb.flip(-1), fused_raw.flip(-1))
                        scalar = model.initial_scale.float()
                        current = raw * scalar * torch.exp(.5 * (delta + cached_flip_delta.flip(-1)))
                        full = torch.exp(.5 * (orig_pred.log() + true_flip_pred.flip(-1).log()))
                        candidates = {
                            "current_refiner": current,
                            "raw_flip_scalar": fused_raw * scalar,
                            "raw_flip_then_refiner": fused_raw * scalar * torch.exp(.5 * (fused_delta + fused_flip_delta.flip(-1))),
                            "full_orientation_fusion": full,
                            "mix_current_full": torch.exp(.5 * (current.log() + full.log())),
                        }
                        candidates = {name: pred.float().cpu().numpy()[:, 0] for name, pred in candidates.items()}
                        for j, pos in enumerate(positions):
                            gt = batch["gt"].numpy()[j, 0]
                            p, g = vectors(batch["raw"].numpy()[j, 0], gt)
                            values = {"baseline": metrics(p, g, 1), "scalar": metrics(p, g, report["initial_scale"])}
                            for name, pred in candidates.items():
                                adjusted, _ = vectors(pred[j], gt)
                                values[name] = metrics(adjusted, g, 1)
                            row = {"development_position": pos, "nyu_index_0based": int(batch["index"][j]),
                                   "fold_id": fold, "valid_pixels": len(p),
                                   **{f"{name}_{key}": value for name, record in values.items() for key, value in record.items()}}
                            old = reference[pos]
                            if int(old["nyu_index_0based"]) != row["nyu_index_0based"] or int(old["fold_id"]) != fold:
                                raise ValueError("Old held-out indices differ")
                            for key in KEYS:
                                if not np.isclose(row[f"current_refiner_{key}"], float(old[f"flip_r10_{key}"]), atol=1e-7, rtol=1e-5):
                                    raise ValueError("Current refiner no longer reproduces the earlier screen")
                            rows.append(row)
            finally:
                dataset.close()
            del model, checkpoint
            torch.cuda.empty_cache()
    rows.sort(key=lambda r: r["development_position"])
    if [r["development_position"] for r in rows] != list(range(795)):
        raise ValueError("Need 795 unique held-out rows")
    scores = {name: aggregate(rows, name) for name in CANDIDATES}
    selected = select_best(scores)
    result = {
        "images": 795, "baseline": aggregate(rows, "baseline"), "scalar": aggregate(rows, "scalar"),
        "candidates": {name: {**config, **scores[name]} for name, config in CANDIDATES.items()},
        "selected_candidate": selected, "selected_metrics": scores[selected],
        "absrel_reduction_vs_raw_percent": 100 * (1 - scores[selected]["absrel"] / aggregate(rows, "baseline")["absrel"]),
        "extra_reduction_vs_current_refiner_percent": 100 * (1 - scores[selected]["absrel"] / scores["current_refiner"]["absrel"]),
        "selection": "Minimum merged-OOF AbsRel; exact ties prefer fewer base, then refiner forwards",
        "fusion": "Geometric mean of positive depths (or aligned log residuals)",
        "scalar_note": "All candidates retain the original other-four-fold scalar; no scalar is refitted in this experiment",
        "score_scope": "Development method selection; selected score is not unbiased nested-CV performance",
        "manifest": c["manifest"], "flip_cache_sha256": digest(c["flip_cache"]),
        "refiner_cv_sha256": digest(c["experiment"] / "summary.json"),
        "code_sha256": digest(Path(__file__)), "test_evaluation": False,
    }
    out.mkdir(parents=True)
    with (out / "out_of_fold_per_image.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    atomic_json(result, out / "summary.json")
    print("\nFULL PIPELINE FLIP SCREEN (795 development images)", flush=True)
    for name in CANDIDATES:
        r = scores[name]
        print(f"{name:25s} | AbsRel {r['absrel']:.8f} | RMSE {r['rmse_m']:.6f} | delta1 {r['delta1']:.6f}", flush=True)
    print("Selected candidate:", selected, flush=True)
    print("Selected metrics:", json.dumps(scores[selected]), flush=True)
    print("AbsRel reduction vs raw (%):", result["absrel_reduction_vs_raw_percent"], flush=True)
    print("Extra reduction vs current refiner (%):", result["extra_reduction_vs_current_refiner_percent"], flush=True)
    print("COMPLETE: development-only full-flip screen; no training or test evaluation.", flush=True)
    print("Saved to:", out, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["cache", "screen"])
    args = parser.parse_args()
    import torch
    torch.set_num_threads(4)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    root = Path(__file__).resolve().parents[2]
    if not (root / "part2_reproduction").is_dir():
        raise RuntimeError("Place in proj3_team/part3_improvement/scripts/")
    c = context(root)
    if args.mode == "cache":
        cache_flipped(c)
    else:
        screen(c)


if __name__ == "__main__":
    main()
