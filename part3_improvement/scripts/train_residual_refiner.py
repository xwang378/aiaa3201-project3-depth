"""Train a small RGB/depth residual refiner with the existing scene-grouped folds.

Install beside scene_cv_absrel_scale.py. Modes: smoke, cv.
The pretrained depth network is never loaded or changed. Only official development
images are used. Final epochs are fixed in advance; held-out folds do not select
checkpoints. A full-development deployment fit/test is intentionally a later step.
"""
from pathlib import Path
import argparse
import csv
import json
import math
import os
import time

import numpy as np

from scene_cv_absrel_scale import digest, load_folds, metrics, vectors

CONFIG = {
    "experiment": "residual_refiner_v1",
    "architecture": "4-channel GN U-Net, widths 24/48/96, global and local log-residual heads",
    "inputs": "RGB + log(raw metric depth / 3); no GT/confidence/camera input",
    "initialization": "Zero residual heads; initialize from the other-four-fold scalar",
    "global_log_residual_bound": 0.20,
    "local_log_residual_bound": 0.10,
    "epochs": 12,
    "batch_size": 4,
    "learning_rate": 3e-4,
    "minimum_learning_rate_ratio": 0.1,
    "weight_decay": 1e-4,
    "gradient_clip_norm": 1.0,
    "seed": 42,
    "horizontal_flip_probability": 0.5,
    "augmentation": "Flip RGB, cached depth, GT and original valid mask together",
    "loss": "equal-image clipped AbsRel + 0.05 log-L1 + 0.005 residual-L2 + 0.001 residual-TV",
    "crop": "[45:471,41:601]",
    "gt_range_m_exclusive": [0.001, 10.0],
    "prediction_clip_m": [0.001, 10.0],
    "checkpoint_selection": "Fixed final epoch; never choose an epoch using the outer held-out fold",
    "precision": "CUDA FP16 autocast, FP32 depth/loss arithmetic, GradScaler",
    "base_network": "Frozen; use cached raw predictions, no new base inference",
    "evaluation": "All valid pixels; equal image means, merged OOF over all 795 images",
}


def make_model(initial_scale):
    import torch
    from torch import nn
    import torch.nn.functional as F

    class Block(nn.Sequential):
        def __init__(self, incoming, outgoing):
            super().__init__(
                nn.Conv2d(incoming, outgoing, 3, padding=1, bias=False),
                nn.GroupNorm(8, outgoing), nn.SiLU(),
                nn.Conv2d(outgoing, outgoing, 3, padding=1, bias=False),
                nn.GroupNorm(8, outgoing), nn.SiLU(),
            )

    class Refiner(nn.Module):
        def __init__(self):
            super().__init__()
            self.stem = Block(4, 24)
            self.down1 = Block(24, 48)
            self.down2 = Block(48, 96)
            self.up1 = Block(144, 48)
            self.up0 = Block(72, 24)
            self.local_head = nn.Conv2d(24, 1, 1)
            self.global_head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                                             nn.Linear(96, 32), nn.SiLU(), nn.Linear(32, 1))
            nn.init.zeros_(self.local_head.weight)
            nn.init.zeros_(self.local_head.bias)
            nn.init.zeros_(self.global_head[-1].weight)
            nn.init.zeros_(self.global_head[-1].bias)
            self.register_buffer("initial_scale", torch.tensor(float(initial_scale), dtype=torch.float32))
            self.register_buffer("rgb_mean", torch.tensor([.485, .456, .406]).view(1, 3, 1, 1))
            self.register_buffer("rgb_std", torch.tensor([.229, .224, .225]).view(1, 3, 1, 1))

        def forward(self, rgb, raw_depth):
            rgb = (rgb - self.rgb_mean) / self.rgb_std
            feature_depth = torch.log(raw_depth.clamp(.001, 100) / 3).clamp(-5, 5)
            x0 = self.stem(torch.cat([rgb, feature_depth], dim=1))
            x1 = self.down1(F.avg_pool2d(x0, 2))
            x2 = self.down2(F.avg_pool2d(x1, 2))
            y1 = self.up1(torch.cat([F.interpolate(x2, size=x1.shape[-2:],
                                                   mode="bilinear", align_corners=False), x1], dim=1))
            y0 = self.up0(torch.cat([F.interpolate(y1, size=x0.shape[-2:],
                                                   mode="bilinear", align_corners=False), x0], dim=1))
            global_delta = .20 * torch.tanh(self.global_head(x2)).reshape(-1, 1, 1, 1)
            local_delta = .10 * torch.tanh(self.local_head(y0))
            delta = (global_delta + local_delta).float()
            refined = raw_depth.float() * self.initial_scale.float() * torch.exp(delta)
            return refined, delta

    return Refiner()


def loss_terms(refined, delta, gt, mask):
    import torch
    mask_float = mask.float()
    counts = mask_float.sum(dim=(1, 2, 3)).clamp_min(1)
    safe_gt = torch.where(mask, gt, torch.ones_like(gt))

    def equal_image_mean(values):
        return ((values * mask_float).sum(dim=(1, 2, 3)) / counts).mean()

    clipped = refined.clamp(.001, 10)
    absrel = equal_image_mean((clipped - safe_gt).abs() / safe_gt)
    log_l1 = equal_image_mean((refined.clamp_min(.001).log() - safe_gt.log()).abs())
    penalty = delta.square().mean()
    tv = (delta[:, :, :, 1:] - delta[:, :, :, :-1]).abs().mean()
    tv = tv + (delta[:, :, 1:, :] - delta[:, :, :-1, :]).abs().mean()
    total = absrel + .05 * log_l1 + .005 * penalty + .001 * tv
    return total, {"absrel": absrel, "log_l1": log_l1, "residual_l2": penalty, "residual_tv": tv}


class CachedImages:
    """Duck-typed Dataset; num_workers=0 keeps h5py access in one process."""
    def __init__(self, cache_path, source_path, indices, positions):
        self.cache_path, self.source_path = cache_path, source_path
        self.indices = indices
        self.positions = [int(p) for p in positions]
        self.cache = self.source = None

    def __len__(self):
        return len(self.positions)

    def __getitem__(self, item):
        import h5py
        import torch
        if self.cache is None:
            self.cache = h5py.File(self.cache_path, "r")
            self.source = h5py.File(self.source_path, "r")
        pos = self.positions[item]
        index = int(self.indices[pos])
        rgb = self.source["images"][index].transpose(0, 2, 1).copy()
        raw = self.cache["depth_m"][pos].astype(np.float32)
        gt = self.source["depths"][index].T.copy().astype(np.float32)
        if rgb.shape != (3, 480, 640) or raw.shape != gt.shape or raw.shape != (480, 640):
            raise ValueError(f"Unexpected data shapes at development position {pos}")
        if not np.isfinite(raw).all() or not (raw > 0).all():
            raise ValueError("Invalid cached raw depth")
        mask = np.zeros(gt.shape, dtype=bool)
        mask[45:471, 41:601] = True
        mask &= np.isfinite(gt) & (gt > .001) & (gt < 10)
        if not mask.any():
            raise ValueError("Empty valid mask")
        return {
            "rgb": torch.from_numpy(rgb).float() / 255,
            "raw": torch.from_numpy(raw[None]), "gt": torch.from_numpy(gt[None]),
            "mask": torch.from_numpy(mask[None]), "position": pos, "index": index,
        }

    def close(self):
        for handle in [self.cache, self.source]:
            if handle is not None:
                handle.close()
        self.cache = self.source = None


def seed_all(seed):
    import torch
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def atomic_torch_save(value, path):
    import torch
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, temporary)
    os.replace(temporary, path)


def atomic_json(value, path):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2))
    os.replace(temporary, path)


def summary(rows):
    result = {"images": len(rows)}
    for method in ["baseline", "scalar", "refined"]:
        result[method] = {key: float(np.mean([float(r[f"{method}_{key}"]) for r in rows]))
                          for key in ["absrel", "rmse_m", "delta1"]}
    result["absrel_reduction_vs_raw_percent"] = 100 * (
        1 - result["refined"]["absrel"] / result["baseline"]["absrel"])
    result["absrel_reduction_vs_scalar_percent"] = 100 * (
        1 - result["refined"]["absrel"] / result["scalar"]["absrel"])
    return result


def check_partition(plan, indices):
    folds = load_folds(plan, indices)
    if len(set(indices.tolist())) != 795:
        raise ValueError("Expected 795 unique development indices")
    return folds


def train_one(model, dataset, folder, fold, manifest):
    import torch
    from torch.utils.data import DataLoader

    optimizer = torch.optim.AdamW(model.parameters(), lr=CONFIG["learning_rate"],
                                  weight_decay=CONFIG["weight_decay"])
    scaler = torch.amp.GradScaler("cuda")
    seed = CONFIG["seed"] + fold
    last_path = folder / "last.pt"
    completed = 0
    if last_path.exists():
        saved = torch.load(last_path, map_location="cpu", weights_only=False)
        if saved["manifest"] != manifest or saved["config"] != CONFIG or saved["fold"] != fold:
            raise ValueError("Cannot resume with changed inputs/configuration")
        model.load_state_dict(saved["state_dict"])
        optimizer.load_state_dict(saved["optimizer"])
        scaler.load_state_dict(saved["scaler"])
        completed = int(saved["epoch"])
        print(f"Fold {fold}: resume after epoch {completed}", flush=True)
    started = time.perf_counter()
    model.train()
    for epoch in range(completed, CONFIG["epochs"]):
        seed_all(seed + 1000 * epoch)
        generator = torch.Generator().manual_seed(seed + 1000 * epoch)
        loader = DataLoader(dataset, batch_size=CONFIG["batch_size"], shuffle=True,
                            num_workers=0, pin_memory=True, generator=generator)
        progress = epoch / max(1, CONFIG["epochs"] - 1)
        ratio = .1 + .9 * .5 * (1 + math.cos(math.pi * progress))
        lr = CONFIG["learning_rate"] * ratio
        for group in optimizer.param_groups:
            group["lr"] = lr
        total_loss, batches = 0., 0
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
            loss, components = loss_terms(pred, delta, gt, mask)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite training loss in fold {fold}, epoch {epoch + 1}")
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), CONFIG["gradient_clip_norm"])
            if not torch.isfinite(norm):
                # FP16 can overflow while GradScaler calibrates its initial scale.
                # Skip the update and reduce scaling rather than write invalid weights.
                new_scale = scaler.get_scale() / 2
                if new_scale < 1e-8:
                    raise RuntimeError("Repeated gradient overflow; inspect training numerics")
                scaler.update(new_scale=new_scale)
                print(f"Fold {fold}: skipped overflowing step; AMP scale -> {new_scale:g}", flush=True)
                continue
            scaler.step(optimizer)
            scaler.update()
            total_loss += float(loss.detach())
            batches += 1
            if step == 1 or step % 50 == 0:
                print(f"Fold {fold} | epoch {epoch + 1:02d}/{CONFIG['epochs']} | "
                      f"batch {step}/{len(loader)} | loss {float(loss.detach()):.5f}", flush=True)
        if not batches:
            raise RuntimeError("No finite optimizer updates in this epoch")
        atomic_torch_save({
            "state_dict": model.state_dict(), "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict(), "epoch": epoch + 1, "fold": fold,
            "manifest": manifest, "config": CONFIG,
        }, last_path)
        print(f"Fold {fold} | epoch {epoch + 1} saved | mean loss {total_loss / batches:.6f} | "
              f"lr {lr:.2g} | elapsed {time.perf_counter() - started:.0f}s", flush=True)
    atomic_torch_save({
        "state_dict": model.state_dict(), "config": CONFIG, "manifest": manifest,
        "fold": fold, "initial_scale": float(model.initial_scale), "epochs": CONFIG["epochs"],
    }, folder / "model.pt")


def evaluate_one(model, dataset, fold, initial_scale):
    import torch
    from torch.utils.data import DataLoader
    model.eval()
    rows = []
    loader = DataLoader(dataset, batch_size=CONFIG["batch_size"], shuffle=False,
                        num_workers=0, pin_memory=True)
    with torch.inference_mode():
        for batch in loader:
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                refined, _ = model(batch["rgb"].cuda(non_blocking=True),
                                   batch["raw"].cuda(non_blocking=True))
            refined = refined.float().cpu().numpy()[:, 0]
            raw, gt = batch["raw"].numpy()[:, 0], batch["gt"].numpy()[:, 0]
            for j in range(len(refined)):
                p, g = vectors(raw[j], gt[j])
                adjusted, _ = vectors(refined[j], gt[j])
                base, scalar, new = metrics(p, g, 1.), metrics(p, g, initial_scale), metrics(adjusted, g, 1.)
                rows.append({
                    "development_position": int(batch["position"][j]),
                    "nyu_index_0based": int(batch["index"][j]), "fold_id": fold,
                    "scalar_scale": initial_scale, "valid_pixels": len(p),
                    **{f"baseline_{k}": v for k, v in base.items()},
                    **{f"scalar_{k}": v for k, v in scalar.items()},
                    **{f"refined_{k}": v for k, v in new.items()},
                })
    return rows


def smoke():
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")
    seed_all(42)
    model = make_model(.94).cuda()
    rgb = torch.full((1, 3, 480, 640), .5, device="cuda")
    raw = torch.full((1, 1, 480, 640), 3.4, device="cuda")
    gt = torch.full_like(raw, 3.)
    mask = torch.zeros_like(raw, dtype=torch.bool)
    mask[:, :, 45:471, 41:601] = True
    torch.cuda.reset_peak_memory_stats()
    with torch.autocast(device_type="cuda", dtype=torch.float16):
        pred, delta = model(rgb, raw)
    if pred.shape != raw.shape or not torch.allclose(pred, raw * .94, atol=1e-5, rtol=1e-5):
        raise RuntimeError("Zero-initialized model does not reproduce scalar correction")
    if not torch.isfinite(pred).all() or not (pred > 0).all() or not torch.all(delta == 0):
        raise RuntimeError("Invalid initial output")
    loss, _ = loss_terms(pred, delta, gt, mask)
    loss.backward()
    if model.local_head.bias.grad is None or float(model.local_head.bias.grad.abs().sum()) == 0:
        raise RuntimeError("Residual head does not receive a gradient")
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    optimizer.step()
    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.float16):
        after, _ = model(rgb, raw)
    if torch.allclose(after, pred, atol=1e-6, rtol=1e-6):
        raise RuntimeError("Optimizer did not update predictions")
    print("SMOKE PASS: full-size forward, scalar initialization, finite backward and optimizer update.", flush=True)
    print("Trainable parameters:", sum(p.numel() for p in model.parameters()), flush=True)
    print("GPU:", torch.cuda.get_device_name(0), flush=True)
    print("Peak GPU allocated MiB:", torch.cuda.max_memory_allocated() / 2 ** 20, flush=True)
    print("No dataset, folds, test predictions or existing results were read/modified.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["smoke", "cv"])
    args = parser.parse_args()
    import torch
    torch.set_num_threads(4)
    if args.mode == "smoke":
        smoke()
        return
    import h5py
    from scipy.io import loadmat
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")
    root = Path(__file__).resolve().parents[2]
    if not (root / "part2_reproduction").is_dir():
        raise RuntimeError("Place in proj3_team/part3_improvement/scripts/")
    results = root / "part3_improvement/results"
    folds_path = results / "scene_cv_5fold/folds.json"
    scalar_cv_path = results / "scene_cv_5fold/scale_absrel_v1/cross_validation/summary.json"
    cache_path = results / "nyu_development/raw_predictions.h5"
    source_path = Path("/data/disk1/shared/aiaa3201/project3_depth/nyu_depth_v2_labeled.mat")
    split_path = source_path.parent / "splits.mat"
    output = results / "scene_cv_5fold/residual_refiner_v1"
    output.mkdir(parents=True, exist_ok=True)
    split = loadmat(split_path)
    indices = split["trainNdxs"].reshape(-1).astype(np.int64) - 1
    test_indices = split["testNdxs"].reshape(-1).astype(np.int64) - 1
    if len(indices) != 795 or len(test_indices) != 654 or set(indices) & set(test_indices):
        raise ValueError("Invalid official split")
    plan = json.loads(folds_path.read_text())
    image_folds = check_partition(plan, indices)
    scalar_cv = json.loads(scalar_cv_path.read_text())
    scalar_folds = {f["fold_id"]: f for f in scalar_cv["folds"]}
    if set(scalar_folds) != set(range(5)) or scalar_cv["test_evaluation"]:
        raise ValueError("Need completed development-only scalar scene CV")
    print("Hashing development inputs and training script...", flush=True)
    inputs = {"folds_sha256": digest(folds_path), "development_cache_sha256": digest(cache_path)}
    if inputs != scalar_cv["inputs"]:
        raise ValueError("Development cache or grouping differs from scalar baseline")
    manifest = {
        **inputs, "scalar_cv_sha256": digest(scalar_cv_path),
        "nyu_labeled_sha256": digest(source_path), "training_code_sha256": digest(Path(__file__)),
        "torch": torch.__version__, "numpy": np.__version__, "h5py": h5py.__version__,
        "gpu": torch.cuda.get_device_name(0),
    }
    with h5py.File(cache_path, "r") as cache:
        if cache["depth_m"].shape != (795, 480, 640) or not cache["done"][:].all():
            raise ValueError("Incomplete development cache")
        if not np.array_equal(cache["nyu_index_0based"][:], indices):
            raise ValueError("Unexpected cached prediction ordering")
    spec_path = output / "protocol.json"
    spec = {"config": CONFIG, "manifest": manifest}
    if spec_path.exists():
        if json.loads(spec_path.read_text()) != spec:
            raise ValueError("Existing training experiment has different config/inputs")
    else:
        atomic_json(spec, spec_path)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    all_rows, fold_reports = [], []
    for fold in range(5):
        initial_scale = float(scalar_folds[fold]["scale"])
        folder = output / f"fold_{fold}"
        folder.mkdir(exist_ok=True)
        report_path, csv_path = folder / "summary.json", folder / "held_out_per_image.csv"
        if report_path.exists():
            report = json.loads(report_path.read_text())
            if report["manifest"] != manifest or report["config"] != CONFIG:
                raise ValueError("Completed fold has different configuration")
            if digest(folder / "model.pt") != report["model_sha256"]:
                raise ValueError("Completed model checkpoint changed")
            with csv_path.open() as stream:
                rows = list(csv.DictReader(stream))
            print(f"Fold {fold} already completed; reusing held-out results.", flush=True)
        else:
            fit_positions = np.flatnonzero(image_folds != fold)
            held_positions = np.flatnonzero(image_folds == fold)
            if not len(fit_positions) or not len(held_positions):
                raise ValueError("Empty fit or held-out fold")
            print(f"\nFOLD {fold}: fit {len(fit_positions)}, held-out {len(held_positions)}, "
                  f"initial scalar {initial_scale:.8f}", flush=True)
            seed_all(CONFIG["seed"] + fold)
            model = make_model(initial_scale).cuda()
            print("Trainable parameters:", sum(p.numel() for p in model.parameters()), flush=True)
            training = CachedImages(cache_path, source_path, indices, fit_positions)
            held_out = CachedImages(cache_path, source_path, indices, held_positions)
            try:
                train_one(model, training, folder, fold, manifest)
                # First held-out evaluation happens only after the fixed final epoch.
                rows = evaluate_one(model, held_out, fold, initial_scale)
            finally:
                training.close()
                held_out.close()
            report = {"fold_id": fold, "fit_images": len(fit_positions),
                      "initial_scale": initial_scale, **summary(rows), "config": CONFIG,
                      "manifest": manifest, "model_sha256": digest(folder / "model.pt")}
            for method, original in [("baseline", "baseline"), ("scalar", "calibrated")]:
                for key in ["absrel", "rmse_m", "delta1"]:
                    if not np.isclose(report[method][key], scalar_folds[fold]["held_out"][original][key],
                                      atol=1e-7, rtol=1e-6):
                        raise ValueError("Held-out scalar baseline no longer matches fixed CV")
            with csv_path.open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            atomic_json(report, report_path)
            del model
            torch.cuda.empty_cache()
        expected = set(np.flatnonzero(image_folds == fold).tolist())
        if {int(r["development_position"]) for r in rows} != expected or len(rows) != len(expected):
            raise ValueError("Held-out results do not cover exactly this fold")
        all_rows.extend(rows)
        fold_reports.append(report)
        print(f"Fold {fold} held-out AbsRel | raw {report['baseline']['absrel']:.6f} | "
              f"scalar {report['scalar']['absrel']:.6f} | refined {report['refined']['absrel']:.6f}", flush=True)
    all_rows.sort(key=lambda r: int(r["development_position"]))
    if [int(r["development_position"]) for r in all_rows] != list(range(795)):
        raise ValueError("OOF results must contain all 795 images exactly once")
    result = {"out_of_fold": summary(all_rows), "folds": fold_reports,
              "config": CONFIG, "manifest": manifest, "test_evaluation": False,
              "selection_note": "This architecture/protocol is a development candidate. "
                                "Do not describe repeated CV-guided experiments as an untouched benchmark."}
    with (output / "out_of_fold_per_image.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(all_rows[0]))
        writer.writeheader()
        writer.writerows(all_rows)
    atomic_json(result, output / "summary.json")
    print("\nRESIDUAL REFINER OOF RESULTS (all 795 held-out images equally weighted)", flush=True)
    print(json.dumps(result["out_of_fold"], indent=2), flush=True)
    print("COMPLETE: scene-grouped training/validation only; no test fitting or evaluation.", flush=True)
    print("Saved to:", output, flush=True)


if __name__ == "__main__":
    main()
