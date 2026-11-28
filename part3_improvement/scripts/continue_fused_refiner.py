"""Continue fold refiners on flip-fused development depths; fixed 24/36 epochs.

Each fold starts from its OWN 12-epoch model, trains on the other four folds,
then evaluates fixed checkpoints/ensembles on its held-out scenes. No test data
or per-fold best-epoch selection. Install beside explore_full_flip.py.
"""
from pathlib import Path
import csv
import json
import math
import time

import numpy as np

from explore_full_flip import context
from scene_cv_absrel_scale import digest, metrics, vectors
from train_residual_refiner import (
    CONFIG, CachedImages, atomic_json, atomic_torch_save, loss_terms, make_model, seed_all,
)

STAGES = {24: {"extra_epochs": 12, "learning_rate": 1e-4, "seed_offset": 20000},
          36: {"extra_epochs": 12, "learning_rate": 5e-5, "seed_offset": 40000}}
CANDIDATES = {"epoch12": [12], "epoch24": [24], "epoch36": [36],
              "ensemble12_24": [12, 24], "ensemble24_36": [24, 36],
              "ensemble12_24_36": [12, 24, 36]}
SPEC = {
    "experiment": "fused_refiner_v2",
    "initial_training": "Unchanged 12-epoch raw-depth refiner, trained on the other four folds",
    "continuation_input": "geometric mean of original and aligned base-model flipped depth",
    "stages": {str(k): v for k, v in STAGES.items()},
    "optimizer": "New AdamW per continuation stage, original weight decay/loss/clip settings",
    "lr_schedule": "Cosine from stage LR to 0.1 * stage LR over 12 epochs",
    "candidates": CANDIDATES,
    "inference": "Refiner-only horizontal flip fusion, residual strength 1.0",
    "ensemble": "Geometric mean of member refined depths",
    "selection": "Lowest merged-OOF AbsRel; exact ties prefer fewer members, then lower total epoch",
    "checkpoint_rule": "Fixed 24/36-epoch stages; no per-fold held-out best checkpoint",
    "data": "Official 795 development images; same fixed scene-disjoint five folds",
    "base_training_config": CONFIG,
}


def aggregate(rows, name):
    return {k: float(np.mean([float(r[f"{name}_{k}"]) for r in rows]))
            for k in ["absrel", "rmse_m", "delta1"]}


def select_best(scores):
    return min(scores, key=lambda name: (
        scores[name]["absrel"], len(CANDIDATES[name]), max(CANDIDATES[name]), name
    ))


class FusedImages(CachedImages):
    def __init__(self, cache, source, indices, positions, flipped_path):
        super().__init__(cache, source, indices, positions)
        self.flipped_path = flipped_path
        self.flipped = None

    def __getitem__(self, item):
        import h5py
        import torch
        result = super().__getitem__(item)
        if self.flipped is None:
            self.flipped = h5py.File(self.flipped_path, "r")
        pos = result["position"]
        flipped = self.flipped["depth_m"][pos].astype(np.float32)
        if flipped.shape != (480, 640) or not np.isfinite(flipped).all() or not (flipped > 0).all():
            raise ValueError("Invalid aligned flipped depth")
        result["flipped_raw"] = torch.from_numpy(flipped[None])
        return result

    def close(self):
        super().close()
        if self.flipped is not None:
            self.flipped.close()
            self.flipped = None


def fuse_batch(batch):
    import torch
    raw = batch["raw"].cuda(non_blocking=True)
    flipped = batch["flipped_raw"].cuda(non_blocking=True)
    return torch.exp(.5 * (raw.log() + flipped.log()))


def train_stage(model, dataset, folder, stage, fold, protocol, source_hash):
    import torch
    from torch.utils.data import DataLoader
    schedule = STAGES[stage]
    optimizer = torch.optim.AdamW(model.parameters(), lr=schedule["learning_rate"],
                                  weight_decay=CONFIG["weight_decay"])
    scaler = torch.amp.GradScaler("cuda")
    state_id = {"protocol": protocol, "stage": stage, "fold_id": fold,
                "source_checkpoint_sha256": source_hash}
    last_path = folder / "last.pt"
    completed = 0
    if last_path.exists():
        saved = torch.load(last_path, map_location="cpu", weights_only=False)
        if saved["state_id"] != state_id:
            raise ValueError("Cannot resume with changed stage/input/checkpoint")
        completed = int(saved["completed_stage_epochs"])
        if not 0 <= completed <= schedule["extra_epochs"]:
            raise ValueError("Invalid continuation epoch")
        model.load_state_dict(saved["state_dict"])
        optimizer.load_state_dict(saved["optimizer"])
        scaler.load_state_dict(saved["scaler"])
        print(f"Fold {fold}, stage {stage}: resume after {completed} extra epochs", flush=True)
    started = time.perf_counter()
    model.train()
    for epoch in range(completed, schedule["extra_epochs"]):
        seed = CONFIG["seed"] + fold + schedule["seed_offset"] + 1000 * epoch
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
            rgb = batch["rgb"].cuda(non_blocking=True)
            raw = fuse_batch(batch)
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
                raise RuntimeError("Non-finite continuation loss")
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
                print(f"Fold {fold} stage {stage} | extra epoch {epoch + 1:02d}/12 | "
                      f"batch {step}/{len(loader)} | loss {float(loss.detach()):.5f}", flush=True)
        if not batches:
            raise RuntimeError("No finite optimizer updates")
        atomic_torch_save({"state_dict": model.state_dict(), "optimizer": optimizer.state_dict(),
                           "scaler": scaler.state_dict(), "completed_stage_epochs": epoch + 1,
                           "state_id": state_id}, last_path)
        print(f"Fold {fold} stage {stage} | extra epoch {epoch + 1} saved | "
              f"mean loss {loss_sum / batches:.6f} | elapsed {time.perf_counter() - started:.0f}s", flush=True)
    atomic_torch_save({"state_dict": model.state_dict(), "state_id": state_id,
                       "completed_stage_epochs": schedule["extra_epochs"]}, folder / "model.pt")


def predict_member(model, rgb, fused_raw):
    import torch
    with torch.autocast(device_type="cuda", dtype=torch.float16):
        _, delta = model(rgb, fused_raw)
        _, flipped_delta = model(rgb.flip(-1), fused_raw.flip(-1))
    delta = .5 * (delta + flipped_delta.flip(-1))
    return fused_raw * model.initial_scale.float() * torch.exp(delta.float())


def evaluate_fold(c, fold, members, reference):
    import torch
    from torch.utils.data import DataLoader
    positions = np.flatnonzero(c["image_folds"] == fold)
    dataset = FusedImages(c["cache"], c["source"], c["indices"], positions, c["flip_cache"])
    loader = DataLoader(dataset, batch_size=CONFIG["batch_size"], shuffle=False, num_workers=0, pin_memory=True)
    rows = []
    for model in members.values():
        model.eval()
    try:
        with torch.inference_mode():
            for batch in loader:
                rgb = batch["rgb"].cuda(non_blocking=True)
                fused_raw = fuse_batch(batch)
                predictions = {stage: predict_member(model, rgb, fused_raw) for stage, model in members.items()}
                candidates = {}
                for name, stages in CANDIDATES.items():
                    if len(stages) == 1:
                        pred = predictions[stages[0]]
                    else:
                        pred = torch.exp(torch.stack([predictions[k].log() for k in stages]).mean(dim=0))
                    candidates[name] = pred.float().cpu().numpy()[:, 0]
                gt = batch["gt"].numpy()[:, 0]
                for j in range(len(gt)):
                    pos = int(batch["position"][j])
                    old = reference[pos]
                    if int(old["nyu_index_0based"]) != int(batch["index"][j]) or int(old["fold_id"]) != fold:
                        raise ValueError("Original OOF row index/fold mismatch")
                    row = {"development_position": pos, "nyu_index_0based": int(batch["index"][j]),
                           "fold_id": fold, "valid_pixels": int(old["valid_pixels"]),
                           **{f"{method}_{key}": float(old[f"{method}_{key}"])
                              for method in ["baseline", "scalar"] for key in ["absrel", "rmse_m", "delta1"]}}
                    for name, predicted in candidates.items():
                        p, g = vectors(predicted[j], gt[j])
                        if len(p) != row["valid_pixels"]:
                            raise ValueError("Course mask changed")
                        row.update({f"{name}_{key}": value for key, value in metrics(p, g, 1.).items()})
                    for key in ["absrel", "rmse_m", "delta1"]:
                        if not np.isclose(row[f"epoch12_{key}"], float(old[f"raw_flip_then_refiner_{key}"]), atol=1e-7, rtol=1e-5):
                            raise ValueError("Initial fused-input refiner does not reproduce the previous screen")
                    rows.append(row)
    finally:
        dataset.close()
    return rows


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
    full_screen_path = c["experiment"] / "full_flip_screen_v1/summary.json"
    full_screen = json.loads(full_screen_path.read_text())
    if full_screen["selected_candidate"] != "raw_flip_then_refiner" or full_screen["test_evaluation"]:
        raise ValueError("This continuation is specified for the selected raw_flip_then_refiner pipeline")
    if full_screen["manifest"] != c["manifest"]:
        raise ValueError("Full-flip screen used different development inputs")
    flip_code_hash = digest(Path(__file__).with_name("explore_full_flip.py"))
    if full_screen["code_sha256"] != flip_code_hash or full_screen["refiner_cv_sha256"] != digest(c["experiment"] / "summary.json"):
        raise ValueError("Full-flip screening implementation or source CV changed")
    flip_hash = digest(c["flip_cache"])
    if flip_hash != full_screen["flip_cache_sha256"]:
        raise ValueError("Flipped development predictions changed")
    with h5py.File(c["flip_cache"], "r") as cache:
        if not cache["done"][:].all() or not np.array_equal(cache["nyu_index_0based"][:], c["indices"]):
            raise ValueError("Incomplete/reordered flipped development cache")
        provenance = json.loads(cache.attrs["provenance"])
        if provenance["development_manifest"] != c["manifest"] or not provenance["aligned_to_original_rgb"]:
            raise ValueError("Flipped depths are not aligned with the original RGB")
    with (c["experiment"] / "full_flip_screen_v1/out_of_fold_per_image.csv").open() as stream:
        original_rows = list(csv.DictReader(stream))
    reference = {int(r["development_position"]): r for r in original_rows}
    if len(original_rows) != 795 or set(reference) != set(range(795)):
        raise ValueError("Missing/duplicated reference OOF rows")
    original_folds = {int(f["fold_id"]): f for f in c["cv"]["folds"]}
    checkpoint_hashes = {}
    for fold in range(5):
        path = c["experiment"] / f"fold_{fold}/model.pt"
        checkpoint_hashes[str(fold)] = digest(path)
        if checkpoint_hashes[str(fold)] != original_folds[fold]["model_sha256"]:
            raise ValueError("A source 12-epoch fold model changed")
    protocol = {"spec": SPEC, "original_manifest": c["manifest"],
                "full_flip_screen_sha256": digest(full_screen_path), "flip_cache_sha256": flip_hash,
                "source_models_sha256": checkpoint_hashes, "code_sha256": digest(Path(__file__))}
    out = c["results"] / "scene_cv_5fold/fused_refiner_v2"
    out.mkdir(parents=True, exist_ok=True)
    protocol_path = out / "protocol.json"
    if protocol_path.exists():
        if json.loads(protocol_path.read_text()) != protocol:
            raise ValueError("Existing continuation experiment has different inputs/specification")
    else:
        atomic_json(protocol, protocol_path)
    if (out / "summary.json").exists():
        raise ValueError("Continuation CV already completed; inspect existing results")
    all_rows, fold_records = [], []
    for fold in range(5):
        fold_dir = out / f"fold_{fold}"
        fold_dir.mkdir(exist_ok=True)
        record_path = fold_dir / "summary.json"
        csv_path = fold_dir / "held_out_per_image.csv"
        initial_scale = original_folds[fold]["initial_scale"]
        if record_path.exists():
            record = json.loads(record_path.read_text())
            if record["protocol"] != protocol:
                raise ValueError("Saved fold belongs to a different experiment")
            for stage in STAGES:
                if digest(fold_dir / f"stage_{stage}/model.pt") != record["models_sha256"][str(stage)]:
                    raise ValueError("Saved continuation checkpoint changed")
            with csv_path.open() as stream:
                rows = list(csv.DictReader(stream))
            print(f"Fold {fold} completed earlier; reusing results.", flush=True)
        else:
            positions = np.flatnonzero(c["image_folds"] != fold)
            print(f"\nFOLD {fold}: {len(positions)} fit images; fixed total checkpoints 24 and 36", flush=True)
            previous_path = c["experiment"] / f"fold_{fold}/model.pt"
            model_paths = {12: previous_path}
            training = FusedImages(c["cache"], c["source"], c["indices"], positions, c["flip_cache"])
            try:
                for stage in STAGES:
                    source_hash = digest(previous_path)
                    stage_dir = fold_dir / f"stage_{stage}"
                    stage_dir.mkdir(exist_ok=True)
                    model_path = stage_dir / "model.pt"
                    expected_state = {"protocol": protocol, "stage": stage, "fold_id": fold,
                                      "source_checkpoint_sha256": source_hash}
                    if model_path.exists():
                        checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)
                        if checkpoint["state_id"] != expected_state or checkpoint["completed_stage_epochs"] != 12:
                            raise ValueError("Completed stage belongs to another source/configuration")
                        print(f"Fold {fold}: stage {stage} already trained.", flush=True)
                    else:
                        seed_all(CONFIG["seed"] + fold + STAGES[stage]["seed_offset"])
                        model = make_model(initial_scale).cuda()
                        checkpoint = torch.load(previous_path, map_location="cpu", weights_only=False)
                        model.load_state_dict(checkpoint["state_dict"])
                        train_stage(model, training, stage_dir, stage, fold, protocol, source_hash)
                        del model
                        torch.cuda.empty_cache()
                    model_paths[stage] = model_path
                    previous_path = model_path
                    del checkpoint
            finally:
                training.close()
            members = {}
            try:
                for stage, path in model_paths.items():
                    model = make_model(initial_scale).cuda()
                    state = torch.load(path, map_location="cpu", weights_only=False)
                    model.load_state_dict(state["state_dict"])
                    members[stage] = model
                print(f"Fold {fold}: evaluating fixed checkpoints/ensembles on held-out scenes...", flush=True)
                rows = evaluate_fold(c, fold, members, reference)
            finally:
                members.clear()
                torch.cuda.empty_cache()
            record = {"fold_id": fold, "images": len(rows), "protocol": protocol,
                      "models_sha256": {str(stage): digest(path) for stage, path in model_paths.items()},
                      "candidates": {name: aggregate(rows, name) for name in CANDIDATES}}
            with csv_path.open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            atomic_json(record, record_path)
        expected = set(np.flatnonzero(c["image_folds"] == fold).tolist())
        if len(rows) != len(expected) or {int(r["development_position"]) for r in rows} != expected:
            raise ValueError("Fold results do not cover exactly its held-out images")
        all_rows.extend(rows)
        fold_records.append(record)
        print("Fold", fold, "held-out AbsRel:", {n: round(record["candidates"][n]["absrel"], 6)
                                                  for n in CANDIDATES}, flush=True)
    all_rows.sort(key=lambda r: int(r["development_position"]))
    if [int(r["development_position"]) for r in all_rows] != list(range(795)):
        raise ValueError("OOF must contain all 795 images once")
    scores = {name: aggregate(all_rows, name) for name in CANDIDATES}
    selected = select_best(scores)
    result = {"images": 795, "baseline": aggregate(all_rows, "baseline"), "scalar": aggregate(all_rows, "scalar"),
              "candidates": {name: {"members": CANDIDATES[name], **scores[name]} for name in CANDIDATES},
              "selected_candidate": selected, "selected_members": CANDIDATES[selected],
              "selected_metrics": scores[selected],
              "absrel_reduction_vs_raw_percent": 100 * (1 - scores[selected]["absrel"] / aggregate(all_rows, "baseline")["absrel"]),
              "extra_reduction_vs_fused_epoch12_percent": 100 * (1 - scores[selected]["absrel"] / scores["epoch12"]["absrel"]),
              "protocol": protocol, "folds": fold_records, "test_evaluation": False,
              "score_scope": "Development hyperparameter/checkpoint-ensemble selection; not unbiased nested CV",
              "final_fit_note": "Final development refit must start from the original full-development 12-epoch model, "
                                "then replay selected continuation stages on all 795 fused-depth inputs; never average fold models"}
    with (out / "out_of_fold_per_image.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(all_rows[0]))
        writer.writeheader()
        writer.writerows(all_rows)
    atomic_json(result, out / "summary.json")
    print("\nFUSED REFINER CONTINUATION OOF RESULTS (795 images)", flush=True)
    for name, value in scores.items():
        print(f"{name:20s} | AbsRel {value['absrel']:.8f} | RMSE {value['rmse_m']:.6f} | delta1 {value['delta1']:.6f}", flush=True)
    print("Selected candidate:", selected, "members:", CANDIDATES[selected], flush=True)
    print("Selected metrics:", json.dumps(scores[selected]), flush=True)
    print("AbsRel reduction vs raw (%):", result["absrel_reduction_vs_raw_percent"], flush=True)
    print("Extra reduction vs fused epoch12 (%):", result["extra_reduction_vs_fused_epoch12_percent"], flush=True)
    print("COMPLETE: development continuation/selection only; no test evaluation.", flush=True)
    print("Saved to:", out, flush=True)


if __name__ == "__main__":
    main()
