"""Render the camera feature experiment report from verified result files."""

import argparse
import json
from pathlib import Path


def read(path, name):
    return json.loads((path / name).read_text())


def depth_row(label, scores):
    return f"| {label} | {scores['absrel']:.6f} | {scores['rmse_m']:.6f} | {100 * scores['delta1']:.3f}% |"


def improvement(old, new):
    return 100 * (1 - new / old)


def report(path):
    development = read(path, "ablation.json")
    dev = development["metrics"]
    cv = read(path, "cv_summary.json")
    efficiency = read(path, "efficiency.json")["methods"]
    test = read(path, "test_summary.json")
    app = read(path, "application.json")
    video = read(path, "video_camera_diagnostic.json")
    decision = read(path, "pretest_decision.json")
    frozen = read(path, "frozen.json")
    smoke = read(path, "extraction_smoke.json")
    assert decision["passes_accuracy_and_speed_gate"] and test["images"] == 654
    m = test["metrics"]
    new, old = m["refined"], m["old_ensemble"]
    labels = {
        "raw": "Raw UniDepthV2",
        "scalar": "Global scale",
        "camera": "Per-image camera scale",
        "old_ensemble": "Previous ensemble",
        "refined": "Camera scale and nonlinear feature head",
    }
    lines = [
        "# NYU camera scale and spatial feature correction",
        "",
        f"On the 654 official test images the frozen model achieved AbsRel **{new['absrel']:.6f}**, a **{test['absrel_reduction_vs_raw_percent']:.2f}%** reduction from the matched raw UniDepthV2 run and **{test['absrel_reduction_vs_old_percent']:.2f}%** from the previous ensemble. Median compute time fell from {efficiency['old_ensemble']['median_ms']:.2f} ms to {efficiency['nonlinear']['median_ms']:.2f} ms per image on the same GPU.",
        "",
        "## Method and evaluation protocol",
        "",
        "A frozen UniDepthV2 ViT-S pass supplies focal lengths for per-image calibration. We concatenate 256 decoder channels, 64 depth-branch channels, log depth and log confidence into a 35×46×322 grid. A 5,507-parameter head predicts a bounded log residual, which is upsampled bilinearly and applied to camera-calibrated depth. Enabling feature hooks changed raw depth by 0 m on the first development image.",
        "",
        f"The 795 development images belong to 249 scenes. Each of five folds fits on 636 images and holds out 159. Camera parameters and normalization use only the fitting fold. Sampling uses 4,096 valid pixels per image for the camera and the first 2,048 for the head. Final scores use every valid pixel in crop [45:471,41:601], ground truth strictly between 0.001 and 10 m, clipped predictions and equal image weights.",
        "",
        "## Development ablations",
        "",
        "| Method | AbsRel ↓ | RMSE (m) ↓ | δ1 ↑ |",
        "|---|---:|---:|---:|",
    ]
    dev_labels = [
        ("Raw UniDepthV2", "raw"),
        ("Global scale", "scalar"),
        ("Previous ensemble (same folds)", None),
        ("Per-image camera scale", "camera"),
        ("Global scale and linear head, strength 0.5", "scalar_linear_0.5"),
        ("Global scale and linear head, strength 1.0", "scalar_linear_1.0"),
        ("Camera scale and linear head, strength 0.5", "linear_0.5"),
        ("Camera scale and linear head, strength 1.0", "linear_1.0"),
        ("Camera scale and nonlinear head, strength 0.5", "nonlinear_0.5"),
        ("Camera scale and nonlinear head, strength 1.0", "nonlinear_1.0"),
    ]
    lines += [
        depth_row(label, dev[key] if key else decision["same_fold_prior_ensemble_cv"])
        for label, key in dev_labels
    ]
    contrast = development["contrasts"]
    chosen = cv["selected"]
    lines += [
        "",
        f"The prespecified AbsRel criterion selected `{chosen}`. A global-scale linear-head control isolates feature reuse. Camera scaling improved on global scaling in {contrast['camera minus scalar']['folds_improved']}/5 folds. The selected head improved on camera scaling alone in {contrast[chosen + ' minus camera']['folds_improved']}/5. Adding internal features had a larger effect than choosing between heads. See ablation.json and the per-image records for paired scene intervals and scores.",
        "",
        "## Full-pipeline efficiency",
        "",
        "| Method | Median ms/image ↓ | P95 ms/image ↓ | Peak MiB ↓ |",
        "|---|---:|---:|---:|",
    ]
    for key, label in [
        ("raw", "Raw model"),
        ("camera", "Camera scale"),
        ("linear", "Camera and linear head"),
        ("nonlinear", "Camera and nonlinear head"),
        ("old_ensemble", "Previous ensemble"),
    ]:
        v = efficiency[key]
        lines.append(
            f"| {label} | {v['median_ms']:.2f} | {v['p95_ms']:.2f} | {v['peak_allocated_mib']:.2f} |"
        )
    lines += [
        "",
        "We timed 12 fixed development images twice after three warmups per configuration on an RTX A6000. Timing includes official preprocessing and postprocessing, the base model, feature extraction and correction. It excludes loading, disk I/O, host transfers and scoring.",
        "",
        "## Frozen test evaluation",
        "",
        "| Method | AbsRel ↓ | RMSE (m) ↓ | δ1 ↑ |",
        "|---|---:|---:|---:|",
    ]
    lines += [depth_row(labels[key], m[key]) for key in labels]
    lines += [
        "",
        f"Relative to the previous ensemble, RMSE fell by {improvement(old['rmse_m'], new['rmse_m']):.2f}% and δ1 rose by {100*(new['delta1']-old['delta1']):.3f} percentage points. Per-image AbsRel improved on {test['images_improved_vs_old_absrel']} images and worsened on {test['images_worsened_vs_old_absrel']}. The median, improved and worsened examples share a color scale.",
        "",
        f"We refitted on all 795 development images and froze the architecture, weights and strength {frozen['alpha']:.1f}. All 654 test predictions were generated and checked before ground truth was read for scoring. Previous ensemble depths were rescored from the cache with the same function. Earlier benchmark results were known. Only development scores informed this selection.",
        "",
        "## Depth-aware rendering and video diagnostics",
        "",
        "| Depth input | Alpha MAE, 654 images ↓ | Render MAE, 654 images ↓ | Alpha MAE, NYU 959 ↓ |",
        "|---|---:|---:|---:|",
    ]
    for key, label in labels.items():
        v = app["all_images"][key]
        lines.append(
            f"| {label} | {v['alpha_mae']:.6f} | {v['render_mae']:.6f} | {app['fixed_nyu959'][key]['alpha_mae']:.6f} |"
        )
    err = video["mean_pairwise_log_depth_warp_error"]
    lines += [
        "",
        "Rendering uses a focus distance of 2 m, a 1 m transition, Gaussian sigma of 12 px and background-normalized convolution. Ground-truth depth supplies the synthetic reference for alpha and RGB error.",
        "",
        f"Across {video['frames']} video frames, adjacent scale changes had median {video['adjacent_scale_change_median_percent']:.3f}% and P95 {video['adjacent_scale_change_p95_percent']:.3f}%. The fixed-flow log-depth residual changed from {err['raw']:.6f} for raw UniDepthV2 to {err['camera']:.6f} after camera calibration. This diagnostic tests the camera branch alone. The clip has no depth ground truth. VDA and optical flow supply the video demonstration, and Middlebury uses its verified stereo protocol.",
        "",
        "## Reproduction and outputs",
        "",
        "Run these commands in project3_51 from the proj3_team root on the course server. Reuse the fixed scene split, data paths and base model. Use a separate results directory for retraining.",
        "",
        "```bash",
        "python -u part3_improvement/scripts/run_camera_features.py all",
        "python -u part3_improvement/scripts/evaluate_camera_features.py",
        "python -u part3_improvement/scripts/check_camera_video.py",
        "```",
        "",
        "The archive contains the frozen head, protocol, statistics, per-image scores, figures and scripts. The server also holds development.h5 and test_predictions.h5. Their hashes are in the summaries.",
        "",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(report(args.results), encoding="utf-8")
