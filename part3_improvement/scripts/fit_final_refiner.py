"""Refit the chosen residual refiner on all 795 development images, then freeze.

Install beside train_residual_refiner.py and screen_refiner_inference.py.
No test prediction cache or test-image GT is used for training/evaluation here.
"""
from pathlib import Path
import json
import math
import time

import numpy as np

from scene_cv_absrel_scale import SPEC, digest
from screen_refiner_inference import VARIANTS, select_variant
from train_residual_refiner import (
    CONFIG, CachedImages, atomic_json, atomic_torch_save, check_partition,
    loss_terms, make_model, seed_all,
)


def validate_selection(cv, screen, cv_hash):
    if cv["config"] != CONFIG or cv["test_evaluation"] or cv["out_of_fold"]["images"] != 795:
        raise ValueError("Expected completed development-only residual-refiner CV")
    if screen["test_evaluation"] or screen["images"] != 795:
        raise ValueError("Inference selection must use development images only")
    if screen["manifest"] != cv["manifest"] or screen["cv_summary_sha256"] != cv_hash:
        raise ValueError("Inference screen belongs to another CV experiment")
    if screen["protocol"]["candidate_set"] != VARIANTS or set(screen["variants"]) != set(VARIANTS):
        raise ValueError("Inference candidate set changed")
    selected = screen["selected_variant"]
    scores = {name: record for name, record in screen["variants"].items()}
    if selected != select_variant(scores) or screen["selected_config"] != VARIANTS[selected]:
        raise ValueError("Selected inference variant does not match the fixed selection rule")
    for key in ["absrel", "rmse_m", "delta1"]:
        if not np.isclose(scores["plain_r10"][key], cv["out_of_fold"]["refined"][key],
                          atol=1e-7, rtol=1e-5):
            raise ValueError("Screen did not reproduce original OOF results")
        if screen["selected_metrics"][key] != scores[selected][key]:
            raise ValueError("Inconsistent selected metrics")
    if scores[selected]["absrel"] >= cv["out_of_fold"]["scalar"]["absrel"]:
        raise ValueError("Selected model does not improve the development scalar baseline")
    if len(cv["folds"]) != 5 or sorted(f["fold_id"] for f in cv["folds"]) != list(range(5)):
        raise ValueError("Expected all five distinct fold reports")
    return {"variant": selected, **VARIANTS[selected]}


def train_full(model, dataset, folder, protocol):
    """Same optimizer, loss, augmentations and fixed epoch schedule as fold training."""
    import torch
    from torch.utils.data import DataLoader

    optimizer = torch.optim.AdamW(model.parameters(), lr=CONFIG["learning_rate"],
                                  weight_decay=CONFIG["weight_decay"])
    scaler = torch.amp.GradScaler("cuda")
    completed = 0
    last_path = folder / "last.pt"
    if last_path.exists():
        saved = torch.load(last_path, map_location="cpu", weights_only=False)
        if saved["protocol"] != protocol:
            raise ValueError("Cannot resume a final fit with different data/code/settings")
        completed = int(saved["epoch"])
        if not 0 <= completed <= CONFIG["epochs"]:
            raise ValueError("Invalid saved epoch")
        model.load_state_dict(saved["state_dict"])
        optimizer.load_state_dict(saved["optimizer"])
        scaler.load_state_dict(saved["scaler"])
        print("Resuming full-development fit after epoch", completed, flush=True)
    model.train()
    started = time.perf_counter()
    for epoch in range(completed, CONFIG["epochs"]):
        epoch_seed = protocol["seed"] + 1000 * epoch
        seed_all(epoch_seed)
        loader = DataLoader(dataset, batch_size=CONFIG["batch_size"], shuffle=True,
                            num_workers=0, pin_memory=True,
                            generator=torch.Generator().manual_seed(epoch_seed))
        progress = epoch / max(1, CONFIG["epochs"] - 1)
        ratio = .1 + .9 * .5 * (1 + math.cos(math.pi * progress))
        lr = CONFIG["learning_rate"] * ratio
        for group in optimizer.param_groups:
            group["lr"] = lr
        loss_sum, batches = 0., 0
        for step, batch in enumerate(loader, 1):
            rgb = batch["rgb"].cuda(non_blocking=True)
            raw = batch["raw"].cuda(non_blocking=True)
            gt = batch["gt"].cuda(non_blocking=True)
            mask = batch["mask"].cuda(non_blocking=True)
            flip = torch.rand(len(rgb), device="cuda") < .5
            for tensor in [rgb, raw, gt, mask]:
                tensor[flip] = tensor[flip].flip(-1)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                pred, delta = model(rgb, raw)
            loss, _ = loss_terms(pred, delta, gt, mask)
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite full-development training loss")
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), CONFIG["gradient_clip_norm"])
            if not torch.isfinite(norm):
                new_scale = scaler.get_scale() / 2
                if new_scale < 1e-8:
                    raise RuntimeError("Repeated gradient overflow")
                scaler.update(new_scale=new_scale)
                print("Skipped overflowing step; AMP scale ->", new_scale, flush=True)
                continue
            scaler.step(optimizer)
            scaler.update()
            loss_sum += float(loss.detach())
            batches += 1
            if step == 1 or step % 50 == 0:
                print(f"FULL FIT | epoch {epoch + 1:02d}/{CONFIG['epochs']} | "
                      f"batch {step}/{len(loader)} | loss {float(loss.detach()):.5f}", flush=True)
        if not batches:
            raise RuntimeError("No finite optimizer updates in this epoch")
        atomic_torch_save({
            "state_dict": model.state_dict(), "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict(), "epoch": epoch + 1, "protocol": protocol,
        }, last_path)
        print(f"FULL FIT | epoch {epoch + 1} saved | mean loss {loss_sum / batches:.6f} | "
              f"lr {lr:.2g} | elapsed {time.perf_counter() - started:.0f}s", flush=True)
    atomic_torch_save({
        "state_dict": model.state_dict(), "epochs": CONFIG["epochs"], "protocol": protocol,
    }, folder / "model.pt")


def main():
    import h5py
    import torch
    from scipy.io import loadmat

    torch.set_num_threads(4)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")
    root = Path(__file__).resolve().parents[2]
    if not (root / "part2_reproduction").is_dir():
        raise RuntimeError("Place in proj3_team/part3_improvement/scripts/")
    results = root / "part3_improvement/results"
    experiment = results / "scene_cv_5fold/residual_refiner_v1"
    folder = experiment / "final_model"
    frozen_path = folder / "frozen.json"
    if frozen_path.exists():
        raise RuntimeError("Final model is already frozen; do not retrain it using test feedback")
    cv_path = experiment / "summary.json"
    screen_path = experiment / "inference_screen_v1/summary.json"
    cv = json.loads(cv_path.read_text())
    screen = json.loads(screen_path.read_text())
    inference = validate_selection(cv, screen, digest(cv_path))
    folds_path = results / "scene_cv_5fold/folds.json"
    cache_path = results / "nyu_development/raw_predictions.h5"
    scalar_cv_path = results / "scene_cv_5fold/scale_absrel_v1/cross_validation/summary.json"
    scalar_path = results / "scene_cv_5fold/scale_absrel_v1/final_scale/scale.json"
    source_path = Path("/data/disk1/shared/aiaa3201/project3_depth/nyu_depth_v2_labeled.mat")
    print("Checking fixed development inputs, CV checkpoints and inference selection...", flush=True)
    observed = {
        "folds_sha256": digest(folds_path), "development_cache_sha256": digest(cache_path),
        "scalar_cv_sha256": digest(scalar_cv_path), "nyu_labeled_sha256": digest(source_path),
        "training_code_sha256": digest(Path(__file__).with_name("train_residual_refiner.py")),
        "torch": torch.__version__, "numpy": np.__version__, "h5py": h5py.__version__,
        "gpu": torch.cuda.get_device_name(0),
    }
    if observed != cv["manifest"]:
        raise ValueError("Development data/code/environment differs from CV")
    if digest(Path(__file__).with_name("screen_refiner_inference.py")) != screen["screening_code_sha256"]:
        raise ValueError("Inference screening implementation changed")
    for fold in cv["folds"]:
        k = int(fold["fold_id"])
        model_hash = digest(experiment / f"fold_{k}/model.pt")
        if model_hash != fold["model_sha256"] or model_hash != screen["models_sha256"][str(k)]:
            raise ValueError("A trained CV checkpoint changed")
    scalar = json.loads(scalar_path.read_text())
    if scalar["fit_images"] != 795 or scalar["at_search_boundary"] or scalar["protocol"] != SPEC:
        raise ValueError("Expected the full-development scalar refit under the fixed protocol")
    if scalar["inputs"] != {k: observed[k] for k in ["folds_sha256", "development_cache_sha256"]}:
        raise ValueError("Final scalar uses different development inputs")
    if scalar["cv_summary_sha256"] != observed["scalar_cv_sha256"]:
        raise ValueError("Final scalar does not match scalar CV")
    initial_scale = float(scalar["scale"])
    split = loadmat(source_path.parent / "splits.mat")
    indices = split["trainNdxs"].reshape(-1).astype(np.int64) - 1
    test_indices = split["testNdxs"].reshape(-1).astype(np.int64) - 1
    if len(indices) != 795 or len(test_indices) != 654 or set(indices) & set(test_indices):
        raise ValueError("Invalid official split")
    check_partition(json.loads(folds_path.read_text()), indices)
    with h5py.File(cache_path, "r") as cache:
        if not cache["done"][:].all() or not np.array_equal(cache["nyu_index_0based"][:], indices):
            raise ValueError("Incomplete or reordered development cache")
    protocol = {
        "phase": "full-development residual-refiner refit",
        "fit_images": 795, "seed": 42, "training_config": CONFIG,
        "initial_scalar": initial_scale, "inference": inference,
        "development_manifest": observed,
        "refiner_cv_summary_sha256": digest(cv_path),
        "inference_screen_sha256": digest(screen_path),
        "initial_scalar_sha256": digest(scalar_path),
        "final_training_code_sha256": digest(Path(__file__)),
        "checkpoint_selection": "Fixed final epoch; no test evaluation or held-out epoch selection",
    }
    folder.mkdir(parents=True, exist_ok=True)
    fixed_path = folder / "protocol.json"
    if fixed_path.exists():
        if json.loads(fixed_path.read_text()) != protocol:
            raise ValueError("Existing final-fit protocol differs; refusing to mix runs")
    else:
        atomic_json(protocol, fixed_path)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    seed_all(protocol["seed"])
    model = make_model(initial_scale).cuda()
    torch.cuda.reset_peak_memory_stats()
    dataset = CachedImages(cache_path, source_path, indices, np.arange(795))
    print(f"FULL DEVELOPMENT FIT: 795 images, {CONFIG['epochs']} fixed epochs", flush=True)
    print("Initial scalar:", repr(initial_scale), flush=True)
    print("Frozen inference choice:", inference, flush=True)
    print("Trainable parameters:", sum(p.numel() for p in model.parameters()), flush=True)
    try:
        train_full(model, dataset, folder, protocol)
    finally:
        dataset.close()
    frozen = {
        "status": "Full-development model and inference settings frozen before this model's test evaluation",
        "fit_images": 795, "epochs": CONFIG["epochs"],
        "initial_scalar": initial_scale, "inference": inference,
        "model_sha256": digest(folder / "model.pt"),
        "protocol_sha256": digest(fixed_path),
        "training_peak_gpu_allocated_mib": torch.cuda.max_memory_allocated() / 2 ** 20,
        "training_memory_scope": "Refiner training only; cached base depths, no UniDepthV2 model loaded",
        "test_evaluation": False,
        "warning": "Training losses are fitting scores, not held-out or test performance",
    }
    atomic_json(frozen, frozen_path)
    print("\nFROZEN FINAL RESIDUAL REFINER", flush=True)
    print(json.dumps(frozen, indent=2), flush=True)
    print("COMPLETE: one model trained on all 795 development images; no test evaluation.", flush=True)
    print("Saved to:", folder, flush=True)


if __name__ == "__main__":
    main()
