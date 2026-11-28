"""Replay the selected fused-depth continuation on all 795 development images.

Keeps the existing full-development epoch12 model, continues only the required
stages, then freezes the selected checkpoint ensemble. No test evaluation.
Install beside continue_fused_refiner.py.
"""
from pathlib import Path
import json
import math
import shutil
import time

import numpy as np

from continue_fused_refiner import CANDIDATES, SPEC, STAGES, FusedImages, fuse_batch, select_best
from explore_full_flip import context
from scene_cv_absrel_scale import digest
from train_residual_refiner import CONFIG, atomic_json, atomic_torch_save, loss_terms, make_model, seed_all


def validate_choice(result):
    if result["images"] != 795 or result["test_evaluation"]:
        raise ValueError("Need completed development-only continuation CV")
    if result["protocol"]["spec"] != SPEC or set(result["candidates"]) != set(CANDIDATES):
        raise ValueError("Continuation candidate/training specification changed")
    if sorted(f["fold_id"] for f in result["folds"]) != list(range(5)):
        raise ValueError("Need five completed distinct fold reports")
    selected = result["selected_candidate"]
    if selected != select_best(result["candidates"]):
        raise ValueError("Selected candidate differs from fixed AbsRel selection rule")
    if result["selected_members"] != CANDIDATES[selected]:
        raise ValueError("Selected ensemble membership is inconsistent")
    for name, members in CANDIDATES.items():
        if result["candidates"][name]["members"] != members:
            raise ValueError("Candidate membership changed")
    for key in ["absrel", "rmse_m", "delta1"]:
        if result["selected_metrics"][key] != result["candidates"][selected][key]:
            raise ValueError("Selected metrics are inconsistent")
    return selected, list(CANDIDATES[selected])


def copy_checked(source, destination):
    expected = digest(source)
    if destination.exists():
        if digest(destination) != expected:
            raise ValueError(f"Existing checkpoint copy differs: {destination}")
    else:
        temporary = destination.with_suffix(destination.suffix + ".tmp")
        shutil.copyfile(source, temporary)
        if digest(temporary) != expected:
            raise ValueError("Checkpoint copy verification failed")
        temporary.replace(destination)
    return expected


def train_full_stage(model, dataset, folder, stage, protocol, source_hash):
    import torch
    from torch.utils.data import DataLoader
    schedule = STAGES[stage]
    state_id = {"phase": "all-795 development continuation", "protocol": protocol,
                "stage": stage, "source_checkpoint_sha256": source_hash}
    optimizer = torch.optim.AdamW(model.parameters(), lr=schedule["learning_rate"],
                                  weight_decay=CONFIG["weight_decay"])
    scaler = torch.amp.GradScaler("cuda")
    completed = 0
    last = folder / "last.pt"
    if last.exists():
        saved = torch.load(last, map_location="cpu", weights_only=False)
        if saved["state_id"] != state_id:
            raise ValueError("Cannot resume with changed full-development inputs/specification")
        completed = int(saved["completed_stage_epochs"])
        if not 0 <= completed <= schedule["extra_epochs"]:
            raise ValueError("Invalid continuation epoch")
        model.load_state_dict(saved["state_dict"])
        optimizer.load_state_dict(saved["optimizer"])
        scaler.load_state_dict(saved["scaler"])
        print(f"FINAL stage {stage}: resume after {completed} extra epochs", flush=True)
    model.train()
    started = time.perf_counter()
    for epoch in range(completed, schedule["extra_epochs"]):
        seed = CONFIG["seed"] + schedule["seed_offset"] + 1000 * epoch
        seed_all(seed)
        loader = DataLoader(dataset, batch_size=CONFIG["batch_size"], shuffle=True,
                            num_workers=0, pin_memory=True,
                            generator=torch.Generator().manual_seed(seed))
        progress = epoch / max(1, schedule["extra_epochs"] - 1)
        lr = schedule["learning_rate"] * (.1 + .9 * .5 * (1 + math.cos(math.pi * progress)))
        for group in optimizer.param_groups:
            group["lr"] = lr
        loss_sum, batches = 0., 0
        for step, batch in enumerate(loader, 1):
            rgb, raw = batch["rgb"].cuda(non_blocking=True), fuse_batch(batch)
            gt, mask = batch["gt"].cuda(non_blocking=True), batch["mask"].cuda(non_blocking=True)
            flip = torch.rand(len(rgb), device="cuda") < .5
            for tensor in [rgb, raw, gt, mask]:
                tensor[flip] = tensor[flip].flip(-1)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                pred, delta = model(rgb, raw)
            loss, _ = loss_terms(pred, delta, gt, mask)
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite final continuation loss")
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), CONFIG["gradient_clip_norm"])
            if not torch.isfinite(norm):
                factor = scaler.get_scale() / 2
                if factor < 1e-8:
                    raise RuntimeError("Repeated gradient overflow")
                scaler.update(new_scale=factor)
                print("Skipped overflowing step; AMP scale ->", factor, flush=True)
                continue
            scaler.step(optimizer)
            scaler.update()
            loss_sum += float(loss.detach())
            batches += 1
            if step == 1 or step % 50 == 0:
                print(f"FINAL stage {stage} | extra epoch {epoch + 1:02d}/12 | "
                      f"batch {step}/{len(loader)} | loss {float(loss.detach()):.5f}", flush=True)
        if not batches:
            raise RuntimeError("No finite optimizer updates")
        atomic_torch_save({"state_dict": model.state_dict(), "optimizer": optimizer.state_dict(),
                           "scaler": scaler.state_dict(), "completed_stage_epochs": epoch + 1,
                           "state_id": state_id}, last)
        print(f"FINAL stage {stage} | extra epoch {epoch + 1} saved | "
              f"mean loss {loss_sum / batches:.6f} | elapsed {time.perf_counter() - started:.0f}s", flush=True)
    atomic_torch_save({"state_dict": model.state_dict(), "state_id": state_id,
                       "completed_stage_epochs": schedule["extra_epochs"]}, folder / "model.pt")


def main():
    import h5py
    import torch
    torch.set_num_threads(4)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    root = Path(__file__).resolve().parents[2]
    c = context(root)
    experiment = c["results"] / "scene_cv_5fold/fused_refiner_v2"
    result_path = experiment / "summary.json"
    result = json.loads(result_path.read_text())
    selected, members = validate_choice(result)
    cp = result["protocol"]
    if cp["original_manifest"] != c["manifest"]:
        raise ValueError("Continuation CV used different original inputs")
    if cp["code_sha256"] != digest(Path(__file__).with_name("continue_fused_refiner.py")):
        raise ValueError("Continuation training implementation changed")
    full_flip_path = c["experiment"] / "full_flip_screen_v1/summary.json"
    if cp["full_flip_screen_sha256"] != digest(full_flip_path):
        raise ValueError("Full-flip screen changed")
    if cp["flip_cache_sha256"] != digest(c["flip_cache"]):
        raise ValueError("Flipped development predictions changed")
    with h5py.File(c["flip_cache"], "r") as cache:
        if not cache["done"][:].all() or not np.array_equal(cache["nyu_index_0based"][:], c["indices"]):
            raise ValueError("Flipped development cache is incomplete/reordered")
    for fold in result["folds"]:
        k = int(fold["fold_id"])
        for stage in STAGES:
            path = experiment / f"fold_{k}/stage_{stage}/model.pt"
            if digest(path) != fold["models_sha256"][str(stage)]:
                raise ValueError("A continuation CV checkpoint changed")
    original_final = c["experiment"] / "final_model"
    source_model = original_final / "model.pt"
    source_frozen = json.loads((original_final / "frozen.json").read_text())
    source_protocol = json.loads((original_final / "protocol.json").read_text())
    if source_frozen["fit_images"] != 795 or source_frozen["epochs"] != 12:
        raise ValueError("Source must be the original all-development epoch12 refit")
    if source_frozen["model_sha256"] != digest(source_model) or source_frozen["protocol_sha256"] != digest(original_final / "protocol.json"):
        raise ValueError("Source full-development model/protocol changed")
    if source_protocol["development_manifest"] != c["manifest"] or source_protocol["training_config"] != CONFIG:
        raise ValueError("Source epoch12 model used different inputs/architecture")
    scalar = float(source_frozen["initial_scalar"])
    if source_protocol["initial_scalar"] != scalar:
        raise ValueError("Inconsistent source scalar")
    folder = experiment / "final_model"
    if (folder / "frozen.json").exists():
        raise ValueError("Final fused model already frozen; refusing to retrain")
    folder.mkdir(parents=True, exist_ok=True)
    inference = {"base_fusion": "geometric mean of original and aligned flipped UniDepthV2 depth",
                 "refiner_horizontal_flip_fusion": True, "residual_strength": 1.0,
                 "member_fusion": "geometric mean of member refined depths"}
    protocol = {
        "phase": "all-795 fused-refiner continuation and ensemble freeze", "fit_images": 795,
        "selected_candidate": selected, "selected_members": members, "inference": inference,
        "initial_scalar": scalar, "seed": 42, "continuation_spec": SPEC,
        "development_manifest": c["manifest"], "continuation_cv_sha256": digest(result_path),
        "flip_cache_sha256": cp["flip_cache_sha256"],
        "source_epoch12_sha256": digest(source_model),
        "source_epoch12_frozen_sha256": digest(original_final / "frozen.json"),
        "final_fit_code_sha256": digest(Path(__file__)),
    }
    protocol_path = folder / "protocol.json"
    if protocol_path.exists():
        if json.loads(protocol_path.read_text()) != protocol:
            raise ValueError("Existing final fit has different inputs/selection")
    else:
        atomic_json(protocol, protocol_path)
    copy_checked(source_model, folder / "model_epoch12.pt")
    previous_path = folder / "model_epoch12.pt"
    model_paths = {12: previous_path}
    dataset = FusedImages(c["cache"], c["source"], c["indices"], np.arange(795), c["flip_cache"])
    torch.cuda.reset_peak_memory_stats()
    print("FINAL FUSED REFIT: all 795 development images", flush=True)
    print("Selected global candidate:", selected, "members:", members, flush=True)
    print("Epoch12 source is the all-development model; no fold-model averaging.", flush=True)
    try:
        for stage in STAGES:
            if stage > max(members):
                break
            source_hash = digest(previous_path)
            stage_dir = folder / f"stage_{stage}"
            stage_dir.mkdir(exist_ok=True)
            path = stage_dir / "model.pt"
            expected_state = {"phase": "all-795 development continuation", "protocol": protocol,
                              "stage": stage, "source_checkpoint_sha256": source_hash}
            if path.exists():
                saved = torch.load(path, map_location="cpu", weights_only=False)
                if saved["state_id"] != expected_state or saved["completed_stage_epochs"] != 12:
                    raise ValueError("Completed final continuation has different settings")
                del saved
            else:
                seed_all(CONFIG["seed"] + STAGES[stage]["seed_offset"])
                model = make_model(scalar).cuda()
                saved = torch.load(previous_path, map_location="cpu", weights_only=False)
                model.load_state_dict(saved["state_dict"])
                del saved
                train_full_stage(model, dataset, stage_dir, stage, protocol, source_hash)
                del model
                torch.cuda.empty_cache()
            copy_checked(path, folder / f"model_epoch{stage}.pt")
            previous_path = folder / f"model_epoch{stage}.pt"
            model_paths[stage] = previous_path
    finally:
        dataset.close()
    frozen = {
        "status": "Selected full-development fused-depth members and inference settings frozen before this version's test",
        "fit_images": 795, "selected_candidate": selected, "selected_members": members,
        "initial_scalar": scalar, "inference": inference,
        "models": [{"total_epochs": stage, "file": model_paths[stage].name,
                    "sha256": digest(model_paths[stage])} for stage in members],
        "protocol_sha256": digest(protocol_path),
        "training_peak_gpu_allocated_mib": torch.cuda.max_memory_allocated() / 2 ** 20,
        "training_memory_scope": "Additional refiner continuation only; no UniDepthV2 model loaded",
        "test_evaluation": False,
    }
    atomic_json(frozen, folder / "frozen.json")
    print("\nFROZEN FINAL FUSED REFINER", flush=True)
    print(json.dumps(frozen, indent=2), flush=True)
    print("COMPLETE: selected all-development checkpoints frozen; no test evaluation.", flush=True)
    print("Saved to:", folder, flush=True)


if __name__ == "__main__":
    main()
