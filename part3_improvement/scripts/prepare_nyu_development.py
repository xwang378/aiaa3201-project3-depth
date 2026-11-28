"""Cache RGB-only UniDepthV2 predictions for the official 795 NYU train images.

Place this file in proj3_team/part3_improvement/scripts/ on the server.
No test predictions or Part 1/2 outputs are modified.
"""
from pathlib import Path
from importlib.metadata import version
import hashlib
import json
import os
import sys
import time

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("WANDB_MODE", "disabled")

import h5py
import numpy as np
import torch
from scipy.io import loadmat


def main():
    root = Path(__file__).resolve().parents[2]
    if not (root / "part2_reproduction").is_dir():
        raise RuntimeError("Place this script in proj3_team/part3_improvement/scripts/")
    data = Path("/data/disk1/shared/aiaa3201/project3_depth")
    weights = Path("/data/disk1/shared/aiaa3201/checkpoints/unidepth_v2_vits14")
    out = root / "part3_improvement/results/nyu_development"
    out.mkdir(parents=True, exist_ok=True)
    assert torch.cuda.is_available(), "CUDA is not available"

    split = loadmat(data / "splits.mat")
    indices = split["trainNdxs"].reshape(-1).astype(np.int64) - 1
    test_indices = split["testNdxs"].reshape(-1).astype(np.int64) - 1
    assert len(indices) == len(set(indices.tolist())) == 795
    assert len(test_indices) == len(set(test_indices.tolist())) == 654
    assert not set(indices.tolist()) & set(test_indices.tolist())

    # Fix the development partition before calibration or test evaluation.
    order = np.random.default_rng(42).permutation(len(indices))
    calibration = np.sort(order[:600])
    validation = np.sort(order[600:])
    protocol = {
        "official_split": "trainNdxs only; MATLAB indices minus one",
        "seed": 42,
        "calibration_positions": calibration.tolist(),
        "validation_positions": validation.tolist(),
        "calibration_nyu_indices_0based": indices[calibration].tolist(),
        "validation_nyu_indices_0based": indices[validation].tolist(),
        "note": "Image-level development partition; no scene-disjoint claim.",
    }
    protocol_path = out / "split.json"
    if protocol_path.exists():
        assert json.loads(protocol_path.read_text()) == protocol, "Split has changed"
    else:
        protocol_path.write_text(json.dumps(protocol, indent=2))

    source = root / "third_party/UniDepth"
    source_hash = hashlib.sha256()
    for p in sorted((source / "unidepth").rglob("*.py")):
        source_hash.update(str(p.relative_to(source)).encode())
        source_hash.update(p.read_bytes())
    checkpoint_hashes = {}
    for p in sorted(weights.rglob("*")):
        if p.is_file() and p.suffix in {".json", ".safetensors", ".bin", ".pth", ".pt"}:
            digest = hashlib.sha256()
            with p.open("rb") as stream:
                for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
                    digest.update(block)
            checkpoint_hashes[str(p.relative_to(weights))] = digest.hexdigest()
    assert checkpoint_hashes, "No checkpoint/config files found"
    provenance = {
        "model": "UniDepthV2 ViT-S; RGB-only infer(rgb)",
        "weights_path": str(weights),
        "checkpoint_sha256": checkpoint_hashes,
        "model_source_sha256": source_hash.hexdigest(),
        "versions": {name: version(name) for name in [
            "torch", "torchvision", "numpy", "timm", "einops",
            "huggingface-hub", "safetensors", "h5py", "scipy",
        ]},
        "gpu": torch.cuda.get_device_name(0),
        "resolution_level": "unset; official infer defaults",
        "depth": "Raw float32 metric prediction, no clipping or scale fitting",
    }

    cache_path = out / "raw_predictions.h5"
    with h5py.File(cache_path, "a") as cache:
        if "depth_m" not in cache:
            if len(cache):
                raise RuntimeError("Incomplete cache setup; inspect before retrying")
            cache.create_dataset("depth_m", (795, 480, 640), dtype="f4",
                                 chunks=(1, 480, 640), compression="gzip",
                                 compression_opts=1)
            cache.create_dataset("nyu_index_0based", data=indices)
            cache.create_dataset("done", data=np.zeros(795, dtype=bool))
            cache.attrs["provenance"] = json.dumps(provenance, sort_keys=True)
            cache.flush()
        assert cache["depth_m"].shape == (795, 480, 640)
        assert np.array_equal(cache["nyu_index_0based"][:], indices)
        assert json.loads(cache.attrs["provenance"]) == provenance, (
            "Environment/model differs from existing cache; do not mix runs"
        )
        pending = np.flatnonzero(~cache["done"][:])
        print(f"Cache: {cache_path}", flush=True)
        print(f"Already saved: {795 - len(pending)}/795", flush=True)
        if len(pending):
            sys.path.insert(0, str(source))
            from unidepth.models import UniDepthV2
            model = UniDepthV2.from_pretrained(
                str(weights), local_files_only=True
            ).cuda().eval()
            start = time.perf_counter()
            with h5py.File(data / "nyu_depth_v2_labeled.mat", "r") as src:
                for count, position in enumerate(pending, 1):
                    position = int(position)
                    rgb = src["images"][int(indices[position])].transpose(2, 1, 0).copy()
                    x = torch.from_numpy(rgb).permute(2, 0, 1).cuda()
                    with torch.inference_mode():
                        result = model.infer(x)
                    prediction = result["depth"].float().squeeze().cpu().numpy()
                    assert prediction.shape == (480, 640)
                    assert np.isfinite(prediction).all() and (prediction > 0).all()
                    cache["depth_m"][position] = prediction
                    # Flush prediction before marking it reusable on a later run.
                    cache.flush()
                    cache["done"][position] = True
                    cache.flush()
                    del x, result, prediction
                    if count == 1 or count % 25 == 0 or count == len(pending):
                        print(f"Saved {795 - len(pending) + count}/795 | "
                              f"session elapsed {time.perf_counter() - start:.1f}s",
                              flush=True)
        assert cache["done"][:].all()
    (out / "metadata.json").write_text(json.dumps({
        **provenance,
        "images": 795,
        "calibration_images": 600,
        "validation_images": 195,
        "complete": True,
        "timing_note": "Progress elapsed time includes I/O; not a model speed benchmark",
    }, indent=2))
    print("COMPLETE: 795/795 training predictions saved.", flush=True)
    print("Calibration: 600; validation: 195; test images processed: 0.", flush=True)
    print("Next: fit scale using calibration only; examine validation; freeze before test.",
          flush=True)


if __name__ == "__main__":
    main()
