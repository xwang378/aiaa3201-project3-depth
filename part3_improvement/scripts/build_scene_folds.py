"""Step 1 only: deterministically group official NYU development scenes into 5 folds.

Place in proj3_team/part3_improvement/scripts/. Reads scenes and indices only;
does not fit a scale, inspect depth/RGB values, or evaluate any predictions.
"""
from collections import Counter, defaultdict
from pathlib import Path
import csv
import hashlib
import json

import numpy as np


def decode_chars(raw):
    a = np.asarray(raw)
    if a.dtype.kind in "ui":
        # MATLAB char arrays are UTF-16 code units in v7.3 .mat files.
        units = a.reshape(-1, order="F")
        if len(units) and int(units.max()) > 65535:
            raise ValueError("Unexpected character value in MATLAB scenes field")
        text = units.astype("<u2").tobytes().decode("utf-16-le")
    elif a.dtype.kind == "S":
        text = b"".join(a.reshape(-1).tolist()).decode("utf-8")
    elif a.dtype.kind == "U":
        text = "".join(a.reshape(-1).tolist())
    else:
        raise ValueError(f"Unsupported scene string dtype: {a.dtype}")
    text = text.rstrip("\x00")
    if not text:
        raise ValueError("Empty scene identifier")
    return text


def read_scene_names(handle, image_count):
    import h5py
    if "scenes" not in handle:
        raise KeyError(f"Missing scenes field; available keys: {list(handle.keys())}")
    dataset = handle["scenes"]
    print("scenes field:", dataset.shape, dataset.dtype, flush=True)
    values = dataset[()]
    if values.size != image_count:
        raise ValueError(f"Expected one scene entry per image ({image_count}); "
                         f"found shape {dataset.shape}. Inspect the field before grouping.")
    if h5py.check_dtype(ref=dataset.dtype) is not None:
        names = []
        for reference in values.reshape(-1):
            if not reference:
                raise ValueError("Null reference in scenes field")
            names.append(decode_chars(handle[reference][()]))
        return names
    if values.dtype.kind in "SU":
        return [decode_chars(np.asarray(value)) for value in values.reshape(-1)]
    if h5py.check_string_dtype(dataset.dtype) is not None:
        names = []
        for value in values.reshape(-1):
            text = value.decode("utf-8") if isinstance(value, bytes) else str(value)
            if not text:
                raise ValueError("Empty scene identifier")
            names.append(text.rstrip("\x00"))
        return names
    raise ValueError(f"Unsupported scenes representation: {dataset.shape}, {dataset.dtype}")


def assign_scenes(scene_names, folds=5):
    """Apply the user-specified ordering and lexicographic tie-break rules."""
    grouped = defaultdict(list)
    for position, scene in enumerate(scene_names):
        grouped[scene].append(position)
    alphabetic = sorted(grouped)
    rng = np.random.Generator(np.random.PCG64(42))
    shuffled = [alphabetic[int(i)] for i in rng.permutation(len(alphabetic))]
    # Python sorted is stable: equal scene sizes retain shuffled order.
    processing_order = sorted(shuffled, key=lambda name: -len(grouped[name]))
    image_counts = [0] * folds
    scene_counts = [0] * folds
    assignments = {}
    for name in processing_order:
        fold = min(range(folds), key=lambda k: (image_counts[k], scene_counts[k], k))
        assignments[name] = fold
        image_counts[fold] += len(grouped[name])
        scene_counts[fold] += 1
    image_folds = [assignments[name] for name in scene_names]
    return assignments, image_folds, processing_order, image_counts, scene_counts


def main():
    import h5py
    from scipy.io import loadmat

    root = Path(__file__).resolve().parents[2]
    if not (root / "part2_reproduction").is_dir():
        raise RuntimeError("Place this script in proj3_team/part3_improvement/scripts/")
    data = Path("/data/disk1/shared/aiaa3201/project3_depth")
    split = loadmat(data / "splits.mat")
    train = split["trainNdxs"].reshape(-1).astype(np.int64) - 1
    test = split["testNdxs"].reshape(-1).astype(np.int64) - 1
    assert len(train) == len(set(train.tolist())) == 795
    assert len(test) == len(set(test.tolist())) == 654
    assert set(train.tolist()).isdisjoint(test.tolist())
    with h5py.File(data / "nyu_depth_v2_labeled.mat", "r") as handle:
        image_count = handle["images"].shape[0]
        names = read_scene_names(handle, image_count)
    assert min(train.min(), test.min()) >= 0
    assert max(train.max(), test.max()) < len(names)
    development_scenes = [names[int(index)] for index in train]
    counts = Counter(development_scenes)
    multi = sum(size > 1 for size in counts.values())
    print(f"Development: {len(train)} images; {len(counts)} scenes; "
          f"{multi} multi-image scenes", flush=True)
    print("Example scene identifiers:", sorted(counts)[:5], flush=True)
    if len(counts) != 249 or multi != 229:
        raise RuntimeError("Observed counts differ from the requested 249 scenes / "
                           "229 multi-image scenes. Inspect scenes decoding/data version "
                           "before proceeding; no fold files have been written.")

    mapping, image_folds, order, sizes, scene_sizes = assign_scenes(development_scenes)
    assert len(image_folds) == 795 and set(image_folds) == set(range(5))
    for scene in counts:
        assert len({image_folds[p] for p, s in enumerate(development_scenes) if s == scene}) == 1
    fold_data = []
    for fold in range(5):
        held_out = [p for p, f in enumerate(image_folds) if f == fold]
        others = [p for p, f in enumerate(image_folds) if f != fold]
        held_out_scenes = sorted({development_scenes[p] for p in held_out})
        other_scenes = {development_scenes[p] for p in others}
        assert set(held_out_scenes).isdisjoint(other_scenes)
        assert set(held_out).isdisjoint(others)
        assert len(held_out) + len(others) == 795
        fold_data.append({
            "fold_id": fold,
            "images": len(held_out), "scenes": len(held_out_scenes),
            "scene_names": held_out_scenes,
            "held_out_development_positions": held_out,
            "other_folds_development_positions": others,
            "held_out_nyu_indices_0based": train[held_out].tolist(),
            "other_folds_nyu_indices_0based": train[others].tolist(),
        })
    shared_scenes = sorted(set(development_scenes) & {names[int(i)] for i in test})
    mapping_input = [{"development_position": p, "nyu_index_0based": int(index),
                      "scene": scene} for p, (index, scene) in enumerate(zip(train, development_scenes))]
    plan = {
        "step": "Scene grouping only; no scale fitting or prediction evaluation",
        "source_field": "scenes (exact identifiers, not sceneTypes)",
        "official_split": "trainNdxs, MATLAB indices minus one",
        "development_images": 795, "development_scenes": 249,
        "multi_image_scenes": multi, "n_folds": 5, "fold_ids": [0, 1, 2, 3, 4],
        "seed": 42, "random_generator": "numpy.random.Generator(numpy.random.PCG64(42))",
        "numpy_version": np.__version__,
        "algorithm": [
            "Sort exact scene names lexicographically using Python sorted",
            "Permute the sorted scene indices with PCG64 seed 42",
            "Stable sort scenes by descending development-image count",
            "Assign each entire scene to minimum (image_count, scene_count, fold_id)",
        ],
        "scene_processing_order": order,
        "input_scene_mapping_sha256": hashlib.sha256(
            json.dumps(mapping_input, ensure_ascii=False, sort_keys=True).encode("utf-8")
        ).hexdigest(),
        "scene_exclusivity_verified": True,
        "official_train_test_shared_scene_count": len(shared_scenes),
        "official_train_test_shared_scenes": shared_scenes,
        "folds": fold_data,
    }
    out = root / "part3_improvement/results/scene_cv_5fold"
    paths = [out / name for name in ["folds.json", "scene_assignments.csv", "image_assignments.csv"]]
    if any(path.exists() for path in paths):
        raise RuntimeError("Fold output already exists; refusing to replace a fixed grouping")
    out.mkdir(parents=True, exist_ok=True)
    with paths[1].open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["processing_rank", "scene", "images", "fold_id"])
        writer.writeheader()
        writer.writerows({"processing_rank": rank, "scene": scene,
                          "images": counts[scene], "fold_id": mapping[scene]}
                         for rank, scene in enumerate(order))
    with paths[2].open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["development_position", "nyu_index_0based", "scene", "fold_id"])
        writer.writeheader()
        writer.writerows({**row, "fold_id": image_folds[row["development_position"]]}
                         for row in mapping_input)
    paths[0].write_text(json.dumps(plan, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\nSCENE-GROUPED FOLDS (zero-based fold IDs)", flush=True)
    print("fold_id | images | scenes", flush=True)
    for fold in range(5):
        print(f"{fold:7d} | {sizes[fold]:6d} | {scene_sizes[fold]:6d}", flush=True)
    print("All 795 images assigned once; no scene split across folds.", flush=True)
    print("Official train/test shared scenes:", len(shared_scenes), flush=True)
    if shared_scenes:
        print("NOTE: grouping does not remove overlap in the official train/test split.", flush=True)
    print("COMPLETE: grouping only; existing image split and scales unchanged.", flush=True)
    print("Saved to:", out, flush=True)


if __name__ == "__main__":
    main()
