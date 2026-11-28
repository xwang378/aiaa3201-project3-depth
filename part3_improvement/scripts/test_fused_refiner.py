"""Frozen fused-refiner evaluation. Modes: cache (test RGB flips), test.

Install beside fit_final_fused_refiner.py. No training, calibration, checkpoint
selection or inference-setting selection is performed in either mode.
"""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import os
import sys
import time

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("WANDB_MODE", "disabled")
import numpy as np

from continue_fused_refiner import FusedImages, SPEC, fuse_batch, predict_member
from evaluate_scene_cv_scale import verify_baseline
from explore_full_flip import context
from fit_final_fused_refiner import validate_choice
from scene_cv_absrel_scale import digest, metrics, vectors
from train_residual_refiner import atomic_json, make_model

KEYS = ("absrel", "rmse_m", "delta1")


def aggregate(rows, method):
    return {key: float(np.mean([float(r[f"{method}_{key}"]) for r in rows])) for key in KEYS}


def validate_frozen(frozen, protocol, selected, members):
    if frozen["fit_images"] != 795 or frozen["test_evaluation"]:
        raise ValueError("Expected a completed all-development freeze record")
    if frozen["selected_candidate"] != selected or frozen["selected_members"] != members:
        raise ValueError("Frozen choice differs from development selection")
    if protocol["selected_candidate"] != selected or protocol["selected_members"] != members:
        raise ValueError("Protocol choice differs from development selection")
    if protocol["continuation_spec"] != SPEC or protocol["fit_images"] != 795:
        raise ValueError("Frozen continuation specification differs")
    expected = {"base_fusion": "geometric mean of original and aligned flipped UniDepthV2 depth",
                "refiner_horizontal_flip_fusion": True, "residual_strength": 1.0,
                "member_fusion": "geometric mean of member refined depths"}
    if frozen["inference"] != expected or protocol["inference"] != expected:
        raise ValueError("Inference settings changed")
    if frozen["initial_scalar"] != protocol["initial_scalar"] or not np.isfinite(frozen["initial_scalar"]) or frozen["initial_scalar"] <= 0:
        raise ValueError("Inconsistent initial scalar")
    if sorted(m["total_epochs"] for m in frozen["models"]) != sorted(members):
        raise ValueError("Checkpoint membership differs from the frozen ensemble")


def preflight(root):
    from scipy.io import loadmat
    import h5py
    c = context(root)
    experiment = c["results"] / "scene_cv_5fold/fused_refiner_v2"
    final = experiment / "final_model"
    frozen_path, protocol_path = final / "frozen.json", final / "protocol.json"
    frozen, protocol = json.loads(frozen_path.read_text()), json.loads(protocol_path.read_text())
    cv_path = experiment / "summary.json"
    result = json.loads(cv_path.read_text())
    selected, members = validate_choice(result)
    validate_frozen(frozen, protocol, selected, members)
    if digest(protocol_path) != frozen["protocol_sha256"]:
        raise ValueError("Final protocol changed after freezing")
    if digest(cv_path) != protocol["continuation_cv_sha256"]:
        raise ValueError("Development continuation summary changed")
    if protocol["development_manifest"] != c["manifest"]:
        raise ValueError("Final model used different development inputs")
    if protocol["flip_cache_sha256"] != digest(c["flip_cache"]):
        raise ValueError("Flipped development cache changed")
    if digest(Path(__file__).with_name("fit_final_fused_refiner.py")) != protocol["final_fit_code_sha256"]:
        raise ValueError("Final training implementation changed")
    if digest(Path(__file__).with_name("continue_fused_refiner.py")) != result["protocol"]["code_sha256"]:
        raise ValueError("Continuation implementation changed")
    models = {}
    for record in frozen["models"]:
        stage, filename = int(record["total_epochs"]), record["file"]
        if filename != f"model_epoch{stage}.pt":
            raise ValueError("Unexpected frozen checkpoint filename")
        path = final / filename
        if digest(path) != record["sha256"]:
            raise ValueError("Frozen model weights changed")
        models[stage] = path
    split = loadmat(c["source"].parent / "splits.mat")
    indices = split["testNdxs"].reshape(-1).astype(np.int64) - 1
    if len(indices) != len(set(indices.tolist())) or len(indices) != 654 or set(indices) & set(c["indices"]):
        raise ValueError("Invalid official test split")
    raw_dir = root / "part2_reproduction/results/nyu"
    raw = raw_dir / "predictions.h5"
    with h5py.File(raw, "r") as cache:
        if cache["depth_m"].shape != (654, 480, 640) or not np.array_equal(cache["nyu_index_0based"][:], indices):
            raise ValueError("Original test cache has incorrect shape/ordering")
    c.update({"v2": experiment, "final": final, "frozen": frozen, "protocol": protocol,
              "frozen_sha256": digest(frozen_path), "models": models, "test_indices": indices,
              "test_raw_dir": raw_dir, "test_raw": raw, "test_raw_sha256": digest(raw),
              "test_flip": experiment / "test_flip_cache/predictions.h5"})
    return c


def cache_test_flips(c):
    import h5py
    import torch
    weights = Path("/data/disk1/shared/aiaa3201/checkpoints/unidepth_v2_vits14")
    source_code = c["root"] / "third_party/UniDepth"
    checkpoint_hashes = {str(p.relative_to(weights)): digest(p) for p in sorted(weights.rglob("*"))
                         if p.is_file() and p.suffix in {".json", ".safetensors", ".bin", ".pth", ".pt"}}
    if checkpoint_hashes != c["base_provenance"]["checkpoint_sha256"]:
        raise ValueError("Base weights differ from development predictions")
    code = hashlib.sha256()
    for p in sorted((source_code / "unidepth").rglob("*.py")):
        code.update(str(p.relative_to(source_code)).encode())
        code.update(p.read_bytes())
    if code.hexdigest() != c["base_provenance"]["model_source_sha256"]:
        raise ValueError("Base source differs from development predictions")
    provenance = {"split": "Official 654 testNdxs images", "aligned_to_original_rgb": True,
                  "development_manifest": c["manifest"], "checkpoint_sha256": checkpoint_hashes,
                  "base_source_sha256": code.hexdigest(), "frozen_record_sha256": c["frozen_sha256"],
                  "original_test_cache_sha256": c["test_raw_sha256"], "code_sha256": digest(Path(__file__))}
    path = c["test_flip"]
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "a") as saved:
        if "depth_m" not in saved:
            if len(saved):
                raise ValueError("Incomplete cache setup; inspect before retrying")
            saved.create_dataset("depth_m", (654, 480, 640), dtype="f4", chunks=(1, 480, 640), compression="gzip", compression_opts=1)
            saved.create_dataset("nyu_index_0based", data=c["test_indices"])
            saved.create_dataset("done", data=np.zeros(654, dtype=bool))
            saved.create_dataset("inference_seconds", data=np.full(654, np.nan))
            saved.attrs["provenance"] = json.dumps(provenance, sort_keys=True)
            saved.attrs["complete"] = False
            saved.flush()
        if json.loads(saved.attrs["provenance"]) != provenance or not np.array_equal(saved["nyu_index_0based"][:], c["test_indices"]):
            raise ValueError("Existing test-flip cache belongs to another frozen experiment")
        pending = np.flatnonzero(~saved["done"][:])
        print("Flipped test predictions already saved:", 654 - len(pending), "/654", flush=True)
        if len(pending):
            sys.path.insert(0, str(source_code))
            from unidepth.models import UniDepthV2
            model = UniDepthV2.from_pretrained(str(weights), local_files_only=True).cuda().eval()
            probes = []
            with h5py.File(c["source"], "r") as source, h5py.File(c["test_raw"], "r") as reference:
                # Prediction-only reproduction check; no test GT or fitting is used.
                for pos in [0, 184, 349, 653]:
                    rgb = source["images"][int(c["test_indices"][pos])].transpose(2, 1, 0).copy()
                    x = torch.from_numpy(rgb).permute(2, 0, 1).cuda()
                    with torch.inference_mode():
                        normal = model.infer(x)["depth"].float().squeeze().cpu().numpy()
                    old = reference["depth_m"][pos]
                    difference = float(np.mean(np.abs(normal - old) / np.maximum(old, .001)))
                    if normal.shape != (480, 640) or not np.isfinite(normal).all() or difference > .005:
                        raise ValueError("Base-model reproduction differs; inspect inference settings")
                    probes.append({"test_position": pos, "mean_relative_prediction_difference": difference})
                print("Prediction-only reproduction checks:", probes, flush=True)
                saved.attrs["reproduction_checks"] = json.dumps(probes)
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                for count, pos in enumerate(pending, 1):
                    pos = int(pos)
                    rgb = source["images"][int(c["test_indices"][pos])].transpose(2, 1, 0).copy()
                    x = torch.from_numpy(rgb).permute(2, 0, 1).cuda()
                    torch.cuda.synchronize()
                    started = time.perf_counter()
                    with torch.inference_mode():
                        output = model.infer(x.flip(-1))
                    torch.cuda.synchronize()
                    elapsed = time.perf_counter() - started
                    depth = np.flip(output["depth"].float().squeeze().cpu().numpy(), axis=1).copy()
                    if depth.shape != (480, 640) or not np.isfinite(depth).all() or not (depth > 0).all():
                        raise ValueError("Invalid flipped test depth")
                    saved["depth_m"][pos] = depth
                    saved["inference_seconds"][pos] = elapsed
                    saved.flush()
                    saved["done"][pos] = True
                    saved.flush()
                    del output, x
                    if count == 1 or count % 100 == 0 or count == len(pending):
                        print(f"Saved flipped test {654 - len(pending) + count}/654", flush=True)
                old_peak = float(saved.attrs.get("peak_gpu_allocated_mib", 0))
                saved.attrs["peak_gpu_allocated_mib"] = max(old_peak, torch.cuda.max_memory_allocated() / 2 ** 20)
        if not saved["done"][:].all() or not np.isfinite(saved["inference_seconds"][:]).all():
            raise ValueError("Test flip cache is incomplete")
        saved.attrs["complete"] = True
        seconds = saved["inference_seconds"][:]
        timing = {"scope": "Additional base-model flipped inference only; not full-pipeline latency",
                  "mean_ms": float(seconds.mean() * 1000), "median_ms": float(np.median(seconds) * 1000),
                  "peak_gpu_allocated_mib": float(saved.attrs.get("peak_gpu_allocated_mib", 0)),
                  "precision": "Official UniDepthV2 infer FP16 default", "batch_size": 1,
                  "excludes": "Model/data loading, CPU I/O, input transfer, refiner stage",
                  "warmup": "Prediction-only reproduction probes excluded"}
    atomic_json(timing, path.parent / "efficiency.json")
    print("TEST FLIP CACHE COMPLETE: 654 aligned predictions; no test metrics or fitting.", flush=True)
    print("Saved to:", path, flush=True)


def predict_ensemble(models, rgb, fused_raw):
    import torch
    members = {stage: predict_member(model, rgb, fused_raw) for stage, model in models.items()}
    if len(members) == 1:
        return next(iter(members.values())), members
    combined = torch.exp(torch.stack([p.log() for p in members.values()]).mean(dim=0))
    return combined, members


def outcome_counts(rows, reference):
    diff = np.array([r[f"{reference}_absrel"] - r["refined_absrel"] for r in rows])
    return {"improved": int(np.sum(diff > 1e-12)), "worsened": int(np.sum(diff < -1e-12)),
            "unchanged": int(np.sum(np.abs(diff) <= 1e-12))}


def evaluate(c):
    import h5py
    import torch
    from torch.utils.data import DataLoader
    out = c["v2"] / "test"
    if out.exists():
        raise ValueError("Final fused test output already exists; refusing to overwrite")
    with h5py.File(c["test_flip"], "r") as flipped:
        if not flipped.attrs["complete"] or not flipped["done"][:].all() or not np.array_equal(flipped["nyu_index_0based"][:], c["test_indices"]):
            raise ValueError("Run cache mode to complete test flips first")
        provenance = json.loads(flipped.attrs["provenance"])
        if provenance["frozen_record_sha256"] != c["frozen_sha256"] or provenance["original_test_cache_sha256"] != c["test_raw_sha256"]:
            raise ValueError("Test-flip cache does not match frozen inputs")
        if provenance["code_sha256"] != digest(Path(__file__)):
            raise ValueError("Evaluation code changed after caching")
    scalar = float(c["frozen"]["initial_scalar"])
    baseline_summary = json.loads((c["test_raw_dir"] / "summary.json").read_text())
    with (c["test_raw_dir"] / "per_image_metrics.csv").open() as stream:
        baseline_rows = list(csv.DictReader(stream))
    previous_dir = c["experiment"] / "test"
    previous = json.loads((previous_dir / "test_summary.json").read_text())
    with (previous_dir / "test_per_image.csv").open() as stream:
        previous_rows = {int(r["test_position"]): r for r in csv.DictReader(stream)}
    if set(previous_rows) != set(range(654)) or previous["raw_test_predictions_sha256"] != c["test_raw_sha256"]:
        raise ValueError("Previous refiner baseline uses different test inputs")
    epoch12_hash = next(m["sha256"] for m in c["frozen"]["models"] if m["total_epochs"] == 12)
    if previous["frozen_model_sha256"] != epoch12_hash:
        raise ValueError("Previous refiner baseline uses different epoch12 weights")
    for key in KEYS:
        value = np.mean([float(r[f"refined_{key}"]) for r in previous_rows.values()])
        if not np.isclose(value, previous["refined"][key], atol=1e-12, rtol=1e-10):
            raise ValueError("Previous refiner CSV/summary mismatch")
    scalar_summary = json.loads((c["results"] / "scene_cv_5fold/scale_absrel_v1/test/test_summary.json").read_text())
    if scalar_summary["scale"] != scalar:
        raise ValueError("Scalar baseline differs")
    models = {}
    for stage, path in sorted(c["models"].items()):
        model = make_model(scalar).cuda()
        state = torch.load(path, map_location="cpu", weights_only=False)
        model.load_state_dict(state["state_dict"])
        if not np.isclose(float(model.initial_scale), scalar, atol=1e-7, rtol=1e-7):
            raise ValueError("Member checkpoint has the wrong initial scalar")
        model.eval()
        models[stage] = model
    dataset = FusedImages(c["test_raw"], c["source"], c["test_indices"], np.arange(654), c["test_flip"])
    rows, times = [], []
    out.mkdir(parents=True)
    print("Frozen candidate:", c["frozen"]["selected_candidate"], "members:", list(models), flush=True)
    print("Batch=1; warmup=3; no fitting or candidate selection.", flush=True)
    try:
        warm = dataset[0]
        rgb = warm["rgb"][None].cuda()
        raw = warm["raw"][None].cuda()
        flip_raw = warm["flipped_raw"][None].cuda()
        with torch.inference_mode():
            for _ in range(3):
                warm_out = predict_ensemble(models, rgb, torch.exp(.5 * (raw.log() + flip_raw.log())))
        torch.cuda.synchronize()
        del warm, warm_out, rgb, raw, flip_raw
        torch.cuda.reset_peak_memory_stats()
        loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0, pin_memory=True)
        with h5py.File(out / "predictions.h5", "w") as saved:
            depths = saved.create_dataset("depth_m", (654, 480, 640), dtype="f4", chunks=(1, 480, 640), compression="gzip", compression_opts=1)
            saved.create_dataset("nyu_index_0based", data=c["test_indices"])
            done = saved.create_dataset("done", data=np.zeros(654, dtype=bool))
            saved.attrs["complete"] = False
            saved.attrs["meaning"] = "Raw fused ensemble metric depth, meters; clipping for evaluation only"
            saved.attrs["frozen_record_sha256"] = c["frozen_sha256"]
            with torch.inference_mode():
                for batch in loader:
                    pos, index = int(batch["position"][0]), int(batch["index"][0])
                    rgb = batch["rgb"].cuda(non_blocking=True)
                    raw = batch["raw"].cuda(non_blocking=True)
                    flip_raw = batch["flipped_raw"].cuda(non_blocking=True)
                    torch.cuda.synchronize()
                    started = time.perf_counter()
                    fused_raw = torch.exp(.5 * (raw.log() + flip_raw.log()))
                    prediction, member_predictions = predict_ensemble(models, rgb, fused_raw)
                    torch.cuda.synchronize()
                    times.append(time.perf_counter() - started)
                    array = prediction.float().cpu().numpy()[0, 0]
                    gt = batch["gt"].numpy()[0, 0]
                    p, g = vectors(batch["raw"].numpy()[0, 0], gt)
                    p_new, _ = vectors(array, gt)
                    values = {"baseline": metrics(p, g, 1.), "scalar": metrics(p, g, scalar),
                              "refined": metrics(p_new, g, 1.)}
                    old = previous_rows[pos]
                    if int(old["nyu_index_0based"]) != index or int(old["valid_pixels"]) != len(p):
                        raise ValueError("Previous refiner image/mask mismatch")
                    values["previous_refiner"] = {k: float(old[f"refined_{k}"]) for k in KEYS}
                    for stage, tensor in member_predictions.items():
                        pv, _ = vectors(tensor.float().cpu().numpy()[0, 0], gt)
                        values[f"fused_epoch{stage}"] = metrics(pv, g, 1.)
                    rows.append({"test_position": pos, "nyu_index_0based": index, "valid_pixels": len(p),
                                 **{f"{method}_{key}": value for method, record in values.items() for key, value in record.items()},
                                 "absrel_improvement_vs_raw": values["baseline"]["absrel"] - values["refined"]["absrel"],
                                 "absrel_improvement_vs_previous": values["previous_refiner"]["absrel"] - values["refined"]["absrel"]})
                    depths[pos] = array
                    done[pos] = True
                    if (pos + 1) % 100 == 0 or pos == 653:
                        saved.flush()
                        print(f"Evaluated and saved {pos + 1}/654", flush=True)
            verify_baseline(rows, baseline_summary, baseline_rows)
            if len(rows) != 654 or not done[:].all():
                raise ValueError("Incomplete final evaluation")
            for key in KEYS:
                if not np.isclose(aggregate(rows, "scalar")[key], scalar_summary["calibrated"][key], atol=1e-7, rtol=1e-6):
                    raise ValueError("Scalar baseline metric mismatch")
            if digest(c["final"] / "frozen.json") != c["frozen_sha256"] or digest(c["test_raw"]) != c["test_raw_sha256"]:
                raise ValueError("Frozen inputs changed during evaluation")
            for record in c["frozen"]["models"]:
                if digest(c["final"] / record["file"]) != record["sha256"]:
                    raise ValueError("Frozen member weights changed during evaluation")
            saved.attrs["complete"] = True
    finally:
        dataset.close()
    scores = {name: aggregate(rows, name) for name in ["baseline", "scalar", "previous_refiner", "refined"]}
    elapsed = np.array(times)
    efficiency = {"scope": "Cached-base depth fusion plus selected refiner ensemble only",
                  "batch_size": 1, "warmups_excluded": 3,
                  "mean_ms_per_image": float(elapsed.mean() * 1000),
                  "median_ms_per_image": float(np.median(elapsed) * 1000),
                  "p95_ms_per_image": float(np.percentile(elapsed, 95) * 1000),
                  "peak_gpu_allocated_mib": torch.cuda.max_memory_allocated() / 2 ** 20,
                  "gpu": c["manifest"]["gpu"], "torch": c["manifest"]["torch"],
                  "excludes": "Original/flipped UniDepthV2 inference, I/O, input transfer, metrics",
                  "note": "Not full-pipeline latency or memory; do not add independently measured peaks"}
    final = {"experiment": "scene_cv_5fold/fused_refiner_v2", "images": 654, **scores,
             "absrel_reduction_vs_raw_percent": 100 * (1 - scores["refined"]["absrel"] / scores["baseline"]["absrel"]),
             "absrel_reduction_vs_previous_refiner_percent": 100 * (1 - scores["refined"]["absrel"] / scores["previous_refiner"]["absrel"]),
             "per_image_absrel_vs_raw": outcome_counts(rows, "baseline"),
             "per_image_absrel_vs_previous_refiner": outcome_counts(rows, "previous_refiner"),
             "selected_candidate": c["frozen"]["selected_candidate"], "selected_members": c["frozen"]["selected_members"],
             "inference": c["frozen"]["inference"], "fit_images": 795,
             "member_ablation_not_selection": {f"epoch{stage}": aggregate(rows, f"fused_epoch{stage}") for stage in models},
             "baseline_verified": True, "scalar_baseline_verified": True,
             "frozen_record_sha256": c["frozen_sha256"], "models": c["frozen"]["models"],
             "original_test_cache_sha256": c["test_raw_sha256"], "test_flip_cache_sha256": digest(c["test_flip"]),
             "refined_predictions_sha256": digest(out / "predictions.h5"),
             "efficiency": efficiency,
             "additional_flipped_base_efficiency": json.loads((c["test_flip"].parent / "efficiency.json").read_text()),
             "evaluation_protocol": {"crop": "[45:471,41:601]", "gt_range_m_exclusive": [0.001, 10],
                                     "prediction_clip_m": [0.001, 10], "aggregation": "Equal per-image average over official 654 test images",
                                     "delta1": "max(pred/gt,gt/pred)<1.25", "test_fitting_or_setting_selection": False},
             "history": "Earlier test results were inspected during project development. This model/candidate was selected "
                        "using scene-grouped development scores and frozen before this version's test. Member test scores "
                        "are ablations, not a new rule for selecting a checkpoint or choosing members per image.",
             "limitation": "Original test depths use the teammate cache; flipped test depths use current environment. "
                           "Four prediction-only reproduction checks are recorded, but full numerical identity was not established."}
    ordered = sorted(rows, key=lambda r: r["refined_absrel"])
    selection = {"purpose": "Post-test qualitative analysis only", "median_refined_absrel": ordered[len(ordered) // 2],
                 "highest_refined_absrel": ordered[-3:][::-1],
                 "largest_improvement_vs_raw": max(rows, key=lambda r: r["absrel_improvement_vs_raw"]),
                 "largest_worsening_vs_raw": sorted([r for r in rows if r["absrel_improvement_vs_raw"] < 0],
                                                     key=lambda r: r["absrel_improvement_vs_raw"])[:3]}
    with (out / "test_per_image.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    atomic_json(selection, out / "case_selection.json")
    atomic_json(final, out / "test_summary.json")
    print("\nFINAL FUSED REFINER TEST RESULTS (654 images)", flush=True)
    print(json.dumps(final, indent=2), flush=True)
    print("COMPLETE: frozen ensemble evaluated; raw depths saved; no fitting or selection.", flush=True)
    print("Saved to:", out, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["cache", "test"])
    args = parser.parse_args()
    import torch
    torch.set_num_threads(4)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    root = Path(__file__).resolve().parents[2]
    c = preflight(root)
    if args.mode == "cache":
        cache_test_flips(c)
    else:
        evaluate(c)


if __name__ == "__main__":
    main()
