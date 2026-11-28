"""Compare and evaluate the camera/feature method in proj3_team."""

import csv
import gc
import json
from pathlib import Path
import time
import zipfile

import cv2
import h5py
import numpy as np
import torch
import torch.nn.functional as F
from scipy.io import loadmat

from build_scene_folds import read_scene_names
from make_final_evidence import alpha, blur, mask
from run_camera_features import (
    DATA,
    OUT,
    ROOT,
    SPEC,
    WEIGHTS,
    Head,
    avg,
    digest,
    evaluate,
    load_folds,
    metrics,
    model,
    setup,
    train,
    vectors,
    write,
)
from train_residual_refiner import make_model

SCENE = ROOT / "part3_improvement/results/scene_cv_5fold"
OLD = ROOT / "part3_improvement/results/deployment_batched_v1"
SOURCE = DATA / "nyu_depth_v2_labeled.mat"
FINAL = OUT / "frozen.json"
CANDIDATE = OUT / "final_model.pt"


def ablation(ids):
    """Use identical development inputs and replace only the camera multiplier."""
    path = OUT / "ablation.json"
    if path.exists():
        return json.loads(path.read_text())
    plan = json.loads((SCENE / "folds.json").read_text())
    fold_ids = load_folds(plan, ids)
    scalar_history = json.loads(
        (SCENE / "scale_absrel_v1/cross_validation/summary.json").read_text()
    )
    fold_scales = {x["fold_id"]: x["scale"] for x in scalar_history["folds"]}
    rows = {"raw": [], "scalar": [], "scalar_linear_0.5": [], "scalar_linear_1.0": []}
    with h5py.File(OUT / "development.h5", "r") as cache, h5py.File(
        SOURCE, "r"
    ) as source:
        assert cache["done"][:].all() and np.array_equal(cache["index"][:], ids)
        names = np.array(read_scene_names(source, source["images"].shape[0]))[ids]
        assert all(len(set(fold_ids[names == scene])) == 1 for scene in set(names))
        features = torch.tensor(cache["features"][:].astype("float32"), device="cuda")
        sampled_depth, sampled_gt, coordinates = [], [], []
        for position, index in enumerate(ids):
            gt = source["depths"][int(index)].T
            valid = np.flatnonzero(mask(gt))
            sample = np.random.default_rng(20261115 + int(index)).choice(
                valid, 4096, replace=False
            )
            sampled_depth.append(cache["depth"][position].ravel()[sample])
            sampled_gt.append(gt.ravel()[sample])
            y, x = np.unravel_index(sample[:2048], (480, 640))
            coordinates.append(
                np.stack([2 * (x + 0.5) / 640 - 1, 2 * (y + 0.5) / 480 - 1], -1)
            )
        sampled_depth = np.asarray(sampled_depth, dtype="float64")
        sampled_gt = np.asarray(sampled_gt, dtype="float64")
        coordinates = torch.tensor(
            np.asarray(coordinates)[:, None], dtype=torch.float32, device="cuda"
        )
        zeros = np.zeros(len(ids))
        for k in range(5):
            fit = np.flatnonzero(fold_ids != k)
            held = np.flatnonzero(fold_ids == k)
            camera = {"a": 0.0, "b": float(np.log(fold_scales[k])), "zmean": 0.0}
            net = train(
                features,
                sampled_depth,
                sampled_gt,
                coordinates,
                fit,
                camera,
                zeros,
                False,
                20261115 + 100 * k + 23,
            )
            rows["raw"].extend(
                evaluate(cache, source, ids, held, {**camera, "b": 0.0}, zeros)
            )
            rows["scalar"].extend(evaluate(cache, source, ids, held, camera, zeros))
            for strength in [0.5, 1.0]:
                rows[f"scalar_linear_{strength}"].extend(
                    evaluate(cache, source, ids, held, camera, zeros, net, strength)
                )
            print("SCALAR ABLATION FOLD", k, flush=True)
    del features
    gc.collect()
    torch.cuda.empty_cache()
    original = json.loads((OUT / "oof_per_image.json").read_text())
    combined = rows | original
    per_image = {
        key: np.array([r["absrel"] for r in sorted(rr, key=lambda r: r["position"])])
        for key, rr in combined.items()
    }
    selected = json.loads((OUT / "cv_summary.json").read_text())["selected"]
    for rr in combined.values():
        assert [
            r["index"] for r in sorted(rr, key=lambda r: r["position"])
        ] == ids.tolist()
    rng = np.random.default_rng(42)
    groups = [np.flatnonzero(names == name) for name in sorted(set(names))]
    draw = rng.integers(0, len(groups), size=(3000, len(groups)))
    sizes = np.array([len(group) for group in groups])[draw].sum(axis=1)
    contrasts = {}
    for left, right in [
        ("camera", "scalar"),
        ("scalar_linear_1.0", "scalar"),
        (selected, "camera"),
        (selected, "scalar_linear_1.0"),
        ("nonlinear_1.0", "linear_1.0"),
    ]:
        diff = per_image[left] - per_image[right]
        draws = (
            np.array([diff[group].sum() for group in groups])[draw].sum(axis=1) / sizes
        )
        contrasts[f"{left} minus {right}"] = {
            "delta_absrel": float(diff.mean()),
            "descriptive_scene_bootstrap_95_interval": np.quantile(
                draws, [0.025, 0.975]
            ).tolist(),
            "folds_improved": sum(
                bool(diff[fold_ids == k].mean() < 0) for k in range(5)
            ),
            "scenes_improved": sum(bool(diff[group].mean() < 0) for group in groups),
        }
    result = {
        "metrics": {key: avg(rr) for key, rr in combined.items()},
        "contrasts": contrasts,
        "scenes": len(groups),
        "scope": "Development-only diagnostic ablation; fixed candidate selection from the original CV.",
    }
    write(OUT / "ablation_per_image.json", rows)
    write(path, result)
    return result


def load_head(path, kind):
    state = torch.load(path, weights_only=True, map_location="cpu")
    stats = [state[name].reshape(-1).numpy() for name in ["mu", "std", "localstd"]]
    net = Head(stats, kind == "nonlinear").cuda().eval()
    net.load_state_dict(state)
    return net


class Pipeline:
    def __init__(self, frozen):
        self.base = model()
        self.frozen = frozen
        self.hook = None
        self.last = None
        self.layer = self.base.pixel_decoder.depth_layer.depth_mlp[-1]

    def _capture(self, module, inputs, output):
        self.last = output.detach()

    def configure_hook(self, enabled):
        if self.hook is not None:
            self.hook.remove()
            self.hook = None
        self.last = None
        if enabled:
            self.hook = self.layer.register_forward_hook(self._capture)

    @torch.inference_mode()
    def single(self, x, head=None, strength=1.0):
        with torch.autocast("cuda", dtype=torch.float16):
            result = self.base.infer(x)
        raw = result["depth"].float()
        camera = self.frozen["camera"]
        intrinsics = result["intrinsics"].float()
        z = 0.5 * (
            torch.log(intrinsics[:, 0, 0] / 640) + torch.log(intrinsics[:, 1, 1] / 480)
        )
        scale = torch.exp(camera["b"] + camera["a"] * (z.double() - camera["zmean"]))
        corrected = raw.double() * scale[:, None, None, None]
        if head is None:
            return raw, corrected, corrected
        base = result["depth_features"].float()
        local = F.avg_pool2d(self.last.float().permute(0, 3, 1, 2), 8)
        self.last = None
        size = base.shape[-2:]
        depth = F.adaptive_avg_pool2d(raw.clamp_min(1e-6).log(), size)
        confidence = F.adaptive_avg_pool2d(
            result["confidence"].float().clamp_min(1e-6).log(), size
        )
        grid = torch.cat((base, local, depth, confidence), 1).half().float()
        residual = F.interpolate(
            head(grid), size=(480, 640), mode="bilinear", align_corners=False
        )
        return raw, corrected, corrected * torch.exp(strength * residual.double())

    @torch.inference_mode()
    def raw(self, x):
        with torch.autocast("cuda", dtype=torch.float16):
            return self.base.infer(x)["depth"]

    @torch.inference_mode()
    def ensemble(self, x, members, scale):
        with torch.autocast("cuda", dtype=torch.float16):
            both = self.base.infer(torch.stack([x, x.flip(-1)]))["depth"].float()
            depth = torch.exp(0.5 * (both[:1].log() + both[1:].flip(-1).log()))
            color = x[None].float() / 255
            color_pair = torch.cat([color, color.flip(-1)])
            depth_pair = torch.cat([depth, depth.flip(-1)])
            residuals = []
            for member in members:
                _, residual = member(color_pair, depth_pair)
                residuals.append(0.5 * (residual[:1] + residual[1:].flip(-1)))
        return depth * scale * torch.exp(torch.stack(residuals).float().mean(0))


def rgb_tensor(source, index):
    return torch.from_numpy(
        source["images"][int(index)].transpose(2, 1, 0).copy()
    ).permute(2, 0, 1)


def profile(pipeline, ids, source):
    configuration = SCENE / "fused_refiner_v2/final_model"
    old = json.loads((configuration / "frozen.json").read_text())
    scale = old["initial_scalar"]
    positions = np.linspace(0, 794, 12, dtype=int)
    inputs = [rgb_tensor(source, ids[p]) for p in positions]
    table = {}
    for preset in ["raw", "camera", "linear", "nonlinear", "old_ensemble"]:
        head, ensemble = None, []
        pipeline.configure_hook(preset in ["linear", "nonlinear"])
        if preset in ["linear", "nonlinear"]:
            head = load_head(OUT / f"{preset}_fold0.pt", preset)
        if preset == "old_ensemble":
            for record in old["models"]:
                path = configuration / record["file"]
                assert digest(path) == record["sha256"]
                # The previously trained local checkpoint includes training metadata.
                member = make_model(scale).cuda().eval()
                member.load_state_dict(
                    torch.load(path, map_location="cpu", weights_only=False)[
                        "state_dict"
                    ]
                )
                ensemble.append(member)
            del member
        if preset == "raw":
            run = pipeline.raw
        elif preset == "old_ensemble":
            run = lambda rgb: pipeline.ensemble(rgb, ensemble, scale)
        else:
            run = lambda rgb: pipeline.single(rgb, head)[-1]
        for _ in range(3):
            output = run(inputs[0].cuda())
        torch.cuda.synchronize()
        del output
        torch.cuda.reset_peak_memory_stats()
        timings = []
        for cpu in inputs * 2:
            image = cpu.cuda()
            torch.cuda.synchronize()
            start = time.perf_counter()
            output = run(image)
            torch.cuda.synchronize()
            timings.append((time.perf_counter() - start) * 1000)
            del output, image
        table[preset] = {
            "median_ms": float(np.median(timings)),
            "p95_ms": float(np.percentile(timings, 95)),
            "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
        }
        print("PROFILE", preset, table[preset], flush=True)
        del run, head, ensemble
    result = {
        "methods": table,
        "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "development_indices": ids[positions].tolist(),
        "samples_per_method": 24,
        "warmups": 3,
        "scope": "Batch size one RGB, CUDA synchronized wall time including official preprocessing, base, feature extraction and correction. Excludes load, I/O, transfers and metrics. Each architecture measured with only its own weights resident. Fold 0 heads profile the same architectures as the final head.",
    }
    write(OUT / "efficiency.json", result)
    return table


def lock_predictions(pipeline, head, indices, source):
    path = OUT / "test_predictions.h5"
    pipeline.configure_hook(True)
    frozen_hash = digest(FINAL)
    with h5py.File(path, "a") as cache:
        if "done" not in cache:
            cache.attrs["frozen_sha256"] = frozen_hash
            cache.create_dataset("index", data=indices)
            for method in ["raw", "camera", "refined"]:
                cache.create_dataset(
                    method,
                    (len(indices), 480, 640),
                    dtype="f4",
                    chunks=(1, 480, 640),
                    compression="lzf",
                )
            cache.create_dataset("done", (len(indices),), dtype="bool")
        assert np.array_equal(indices, cache["index"][:])
        assert cache.attrs["frozen_sha256"] == frozen_hash
        for pos, index in enumerate(indices):
            if cache["done"][pos]:
                continue
            predictions = pipeline.single(
                rgb_tensor(source, index).cuda(), head, pipeline.frozen["alpha"]
            )
            for name, tensor in zip(["raw", "camera", "refined"], predictions):
                depth = tensor.float().squeeze().cpu().numpy()
                assert (
                    depth.shape == (480, 640)
                    and np.isfinite(depth).all()
                    and (depth > 0).all()
                )
                cache[name][pos] = depth
            cache.flush()
            cache["done"][pos] = True
            if (pos + 1) % 100 == 0:
                print("LOCKING TEST PREDICTIONS", pos + 1, "/654", flush=True)
        assert cache["done"][:].all()
    lock = {
        "predictions_sha256": digest(path),
        "frozen_sha256": frozen_hash,
        "test_gt_read_before_lock": False,
    }
    write(OUT / "test_predictions_locked.json", lock)
    return path, lock


def evidence(path, lock, source, indices):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cv2.setNumThreads(4)
    evidence_dir = OUT / "evidence"
    evidence_dir.mkdir(exist_ok=True)
    output_rows = []
    methods = ["raw", "scalar", "camera", "old_ensemble", "refined"]
    scores = {name: [] for name in methods}
    app_scores = {name: [] for name in methods}
    fixed = {}
    scalar = json.loads((SCENE / "scale_absrel_v1/final_scale/scale.json").read_text())[
        "scale"
    ]
    assert digest(path) == lock["predictions_sha256"]
    with h5py.File(path, "r") as new, h5py.File(OLD / "predictions.h5", "r") as old:
        assert (
            np.array_equal(indices, old["nyu_index_0based"][:]) and old["done"][:].all()
        )

        def depths(pos):
            result = {name: new[name][pos] for name in ["raw", "camera", "refined"]}
            return result | {
                "scalar": result["raw"] * scalar,
                "old_ensemble": old["depth_m"][pos],
            }

        for position, index in enumerate(indices):
            index = int(index)
            gt = source["depths"][index].T
            valid = mask(gt)
            rgb = source["images"][index].transpose(2, 1, 0)
            a_gt = alpha(gt)
            app_target = blur(rgb, a_gt, True)
            row = {"index": index}
            for name, depth in depths(position).items():
                p, g = vectors(depth, gt)
                metric = metrics(p, g, 1.0)
                a = alpha(depth)
                rendered = blur(rgb, a, True)
                app = {
                    "alpha_mae": float(np.abs(a - a_gt)[valid].mean()),
                    "render_mae": float(
                        np.abs(
                            rendered.astype(np.float32) - app_target.astype(np.float32)
                        )[valid].mean()
                        / 255
                    ),
                }
                scores[name].append(metric)
                app_scores[name].append(app)
                row[name] = metric | app
                if index == 959:
                    fixed[name] = app
                    assert cv2.imwrite(
                        str(evidence_dir / f"nyu959_{name}.png"),
                        cv2.cvtColor(rendered, cv2.COLOR_RGB2BGR),
                    )
            if index == 959:
                assert cv2.imwrite(
                    str(evidence_dir / "nyu959_gt.png"),
                    cv2.cvtColor(app_target, cv2.COLOR_RGB2BGR),
                )
            output_rows.append(row)
        delta = np.array(
            [r["old_ensemble"]["absrel"] - r["refined"]["absrel"] for r in output_rows]
        )
        cases = {
            "median": [
                int(np.argsort([r["refined"]["absrel"] for r in output_rows])[327])
            ],
            "improved": np.argsort(delta)[-3:][::-1],
            "worsened": np.argsort(delta)[:3],
        }
        for tag, positions in cases.items():
            for pos in positions:
                idx = int(indices[pos])
                rgb = source["images"][idx].transpose(2, 1, 0)
                gt = source["depths"][idx].T
                d = depths(pos)
                valid = mask(gt)
                abs_error = np.abs(np.clip(d["refined"], 0.001, 10) - gt)
                panels = [
                    rgb,
                    np.ma.masked_where(~valid, gt),
                    d["raw"],
                    d["camera"],
                    d["old_ensemble"],
                    d["refined"],
                    np.ma.masked_where(~valid, abs_error),
                    np.ma.masked_where(
                        ~valid,
                        np.abs(np.clip(d["old_ensemble"], 0.001, 10) - gt) - abs_error,
                    ),
                ]
                titles = [
                    "RGB",
                    "Ground truth (m)",
                    "Raw (m)",
                    "Camera (m)",
                    "Old ensemble (m)",
                    "Camera + features (m)",
                    "New absolute error (m)",
                    "Old minus new error (m)",
                ]
                fig, axes = plt.subplots(2, 4, figsize=(14, 7), layout="constrained")
                for j, (axis, panel, title) in enumerate(
                    zip(axes.flat, panels, titles)
                ):
                    if j == 0:
                        axis.imshow(panel)
                    else:
                        im = axis.imshow(
                            panel,
                            cmap="turbo" if j < 6 else "magma" if j == 6 else "RdBu",
                            vmin=0 if j < 7 else -0.5,
                            vmax=10 if j < 6 else 2 if j == 6 else 0.5,
                        )
                        fig.colorbar(im, ax=axis, shrink=0.65)
                    axis.set_title(title)
                    axis.axis("off")
                fig.suptitle(
                    f"NYU {idx} | AbsRel old {output_rows[pos]['old_ensemble']['absrel']:.4f}, new {output_rows[pos]['refined']['absrel']:.4f}"
                )
                fig.savefig(evidence_dir / f"{tag}_nyu_{idx}.png", dpi=130)
                plt.close(fig)
    summary = {name: avg(rr) for name, rr in scores.items()}
    result = {
        "images": len(indices),
        "metrics": summary,
        "lock": lock,
        "history": SPEC["history"],
        "prediction_dtype": "float32 meters; metrics use float64 and course crop/mask/clip",
        "absrel_reduction_vs_raw_percent": 100
        * (1 - summary["refined"]["absrel"] / summary["raw"]["absrel"]),
        "absrel_reduction_vs_old_percent": 100
        * (1 - summary["refined"]["absrel"] / summary["old_ensemble"]["absrel"]),
        "images_improved_vs_old_absrel": int((delta > 0).sum()),
        "images_worsened_vs_old_absrel": int((delta < 0).sum()),
        "old_ensemble_source": str(OLD / "predictions.h5"),
    }
    application = {
        "all_images": {
            name: {key: float(np.mean([r[key] for r in rr])) for key in rr[0]}
            for name, rr in app_scores.items()
        },
        "fixed_nyu959": fixed,
        "scope": "Same background-normalized blur as previous experiment. Focus 2 m, transition 1 m and sigma 12 px. GT depth-derived alpha/renderer reference, evaluated on the course mask.",
    }
    write(OUT / "test_per_image.json", output_rows)
    write(OUT / "application.json", application)
    write(OUT / "test_summary.json", result)
    return result


def package():
    archive_path = OUT / "camera_feature_results.zip"
    temporary = archive_path.with_suffix(".tmp")
    with zipfile.ZipFile(temporary, "w", zipfile.ZIP_DEFLATED) as archive:
        for p in sorted(OUT.glob("*")):
            if p.suffix in {".json", ".pt", ".md"}:
                archive.write(p, p.name)
        for p in sorted((OUT / "evidence").glob("*.png")):
            archive.write(p, f"evidence/{p.name}")
        for name in [
            "run_camera_features.py",
            "evaluate_camera_features.py",
            "scene_cv_absrel_scale.py",
            "build_scene_folds.py",
            "train_residual_refiner.py",
            "make_final_evidence.py",
        ]:
            archive.write(ROOT / "part3_improvement/scripts" / name, "scripts/" + name)
        archive.write(SCENE / "folds.json", "folds.json")
    with zipfile.ZipFile(temporary) as archive:
        assert archive.testzip() is None
    temporary.replace(archive_path)
    (OUT / "camera_feature_results.zip.sha256").write_text(
        f"{digest(archive_path)}  {archive_path.name}\n"
    )
    return archive_path


def main():
    ids = setup()
    frozen = json.loads(FINAL.read_text())
    assert (
        digest(CANDIDATE) == frozen["model_sha256"]
        and digest(OUT / "protocol.json") == frozen["protocol_sha256"]
    )
    cv = json.loads((OUT / "cv_summary.json").read_text())
    assert frozen["kind"] == cv["selected"].split("_")[0]
    assert digest(OUT / "development.h5") == cv["development_sha256"]
    result = ablation(ids)
    print("ABLATION", json.dumps(result["metrics"]), flush=True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    pipeline = Pipeline(frozen)
    with h5py.File(SOURCE, "r") as source:
        times = profile(pipeline, ids, source)
        selected = cv["selected"]
        candidate = result["metrics"][selected]
        incumbent = {
            "absrel": 0.100442708149319,
            "rmse_m": 0.4039630908322806,
            "delta1": 0.9058467102404786,
        }
        calibrated = result["metrics"]["scalar"]
        accepted = all(
            candidate[m] < min(incumbent[m], calibrated[m])
            for m in ["absrel", "rmse_m"]
        )
        accepted &= candidate["delta1"] > max(incumbent["delta1"], calibrated["delta1"])
        accepted &= (
            times[frozen["kind"]]["median_ms"] < times["old_ensemble"]["median_ms"]
        )
        decision = {
            "selected": selected,
            "passes_accuracy_and_speed_gate": bool(accepted),
            "cv": candidate,
            "same_fold_prior_ensemble_cv": incumbent,
            "pretest_record": "Original CV selection, then verification against incumbent and same-run scalar plus full-model latency screen.",
            "checkpoint_sha256": digest(WEIGHTS / "model.safetensors"),
        }
        write(OUT / "pretest_decision.json", decision)
        if not accepted:
            print("DEVELOPMENT GATE FAILED", json.dumps(decision), flush=True)
            print("SAVED", package(), flush=True)
            return
        if (OUT / "test_summary.json").exists():
            print("SAVED", package(), flush=True)
            return
        head = load_head(CANDIDATE, frozen["kind"])
        indices = loadmat(DATA / "splits.mat")["testNdxs"].reshape(-1).astype(int) - 1
        assert len(indices) == len(set(indices)) == 654 and not set(
            indices
        ).intersection(ids)
        path, lock = lock_predictions(pipeline, head, indices, source)
        report = evidence(path, lock, source, indices)
    print("FROZEN TEST", json.dumps(report["metrics"]), flush=True)
    print("SAVED", package(), flush=True)


if __name__ == "__main__":
    main()
