"""Create figures, blur demo and notes for the frozen scene-grouped CV experiment.

Place beside scene_cv_absrel_scale.py in proj3_team/part3_improvement/scripts/.
Consumes existing results only; no model inference or parameter fitting.
"""
from pathlib import Path
import csv
import json
import os
import platform
import time

os.environ.setdefault("MPLBACKEND", "Agg")
import numpy as np

from scene_cv_absrel_scale import digest as file_hash

FOCUS_M = 2.0
TRANSITION_M = 1.0
BLUR_SIGMA_PX = 12.0


def read_rows(path):
    with Path(path).open() as stream:
        return list(csv.DictReader(stream))


def select_cases(rows):
    ordered = sorted(rows, key=lambda r: float(r["calibrated_absrel"]))
    requested = [("median_calibrated", ordered[len(ordered) // 2]),
                 ("largest_improvement", max(rows, key=lambda r: float(r["absrel_improvement"])))]
    requested += [(f"hardest_{i + 1}", row) for i, row in enumerate(ordered[-3:][::-1])]
    worsened = sorted([r for r in rows if float(r["absrel_improvement"]) < 0],
                      key=lambda r: float(r["absrel_improvement"]))
    requested += [(f"largest_worsening_{i + 1}", row) for i, row in enumerate(worsened[:3])]
    unique = {}
    for tag, row in requested:
        position = int(row["test_position"])
        if position not in unique:
            unique[position] = {"tags": [], "row": row}
        unique[position]["tags"].append(tag)
    return list(unique.values())


def blur_alpha(depth, focus=FOCUS_M, transition=TRANSITION_M):
    assert transition > 0
    valid = np.isfinite(depth) & (depth > 0)
    alpha = np.zeros(depth.shape, dtype=np.float32)
    alpha[valid] = np.clip((depth[valid] - focus) / transition, 0, 1)
    return alpha


def blend_blur(rgb, blurred, alpha):
    a = alpha[..., None]
    return np.rint(np.clip((1 - a) * rgb.astype(np.float32)
                          + a * blurred.astype(np.float32), 0, 255)).astype(np.uint8)


def valid_mask(gt):
    mask = np.zeros(gt.shape, dtype=bool)
    mask[45:471, 41:601] = True
    return mask & np.isfinite(gt) & (gt > 0.001) & (gt < 10)


def choose_application(test_rows, source):
    """Select one test illustration by a fixed post-evaluation coverage/median rule."""
    median = float(np.median([float(r["calibrated_absrel"]) for r in test_rows]))
    eligible = []
    for row in test_rows:
        gt = source["depths"][int(row["nyu_index_0based"])].T
        g = gt[valid_mask(gt)]
        if len(g) and np.mean(g <= FOCUS_M) >= 0.1 and np.mean(
            g >= FOCUS_M + TRANSITION_M
        ) >= 0.1:
            eligible.append(row)
    pool = eligible if eligible else test_rows
    selected = min(pool, key=lambda r: (
        abs(float(r["calibrated_absrel"]) - median), int(r["nyu_index_0based"])
    ))
    return selected, {
        "split": "test illustration only, selected after fixed-scale evaluation",
        "rule": "Among test images with >=10% valid pixels at <=2m and >=10% "
                "at >=3m, choose the closest to test median calibrated AbsRel; "
                "fall back to closest-to-median test image if no image qualifies.",
        "eligible_images": len(eligible),
        "no_application_parameter_search": True,
    }


def draw_case(plt, rgb, gt, baseline, calibrated, row, tags, destination):
    valid = np.isfinite(gt) & (gt > 0.001) & (gt < 10)
    gt_display = np.ma.masked_where(~valid, gt)
    error0 = np.ma.masked_where(~valid, np.abs(np.clip(baseline, .001, 10) - gt))
    error1 = np.ma.masked_where(~valid, np.abs(np.clip(calibrated, .001, 10) - gt))
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.6), layout="constrained")
    images = [rgb, gt_display, baseline, calibrated, error0, error1]
    titles = ["RGB", "Ground truth (m)", "Original depth (m)",
              "Calibrated depth (m)", "Original absolute error (m)",
              "Calibrated absolute error (m)"]
    for i, (ax, img, title) in enumerate(zip(axes.flat, images, titles)):
        if i == 0:
            ax.imshow(img)
        else:
            im = ax.imshow(img, cmap="magma" if i >= 4 else "turbo",
                           vmin=0, vmax=2 if i >= 4 else 10)
            fig.colorbar(im, ax=ax, shrink=.75)
        ax.set_title(title)
        ax.axis("off")
    fig.suptitle(f"{', '.join(tags)} | NYU index {row['nyu_index_0based']} (0-based)\n"
                 f"AbsRel {float(row['baseline_absrel']):.4f} -> "
                 f"{float(row['calibrated_absrel']):.4f}; "
                 f"RMSE {float(row['baseline_rmse_m']):.3f} -> "
                 f"{float(row['calibrated_rmse_m']):.3f} m\n"
                 "Full-image display; metrics use the course crop. Error colors saturate at 2 m.",
                 fontsize=11)
    fig.savefig(destination, dpi=140)
    plt.close(fig)


def benchmark_scale(raw, scale):
    raw = np.ascontiguousarray(raw, dtype=np.float32)
    output = np.empty_like(raw)
    factor = np.float32(scale)
    for _ in range(20):
        np.multiply(raw, factor, out=output)
    times = []
    for _ in range(200):
        start = time.perf_counter_ns()
        np.multiply(raw, factor, out=output)
        times.append((time.perf_counter_ns() - start) / 1e6)
    cpu = platform.processor() or platform.machine()
    if Path("/proc/cpuinfo").exists():
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                cpu = line.split(":", 1)[-1].strip()
                break
    return {
        "operation": "CPU float32 full-frame multiply into a preallocated output",
        "shape": list(raw.shape), "warmups": 20, "repetitions": 200,
        "mean_ms": float(np.mean(times)), "median_ms": float(np.median(times)),
        "p95_ms": float(np.percentile(times, 95)), "cpu": cpu,
        "numpy": np.__version__, "extra_depth_buffer_bytes": int(output.nbytes),
        "excludes": "allocation, model inference, GPU transfers, I/O, blur and video encoding",
        "gpu_peak_memory": "Not measured by this CPU-only postprocessing benchmark",
    }


def verify_rows(rows, summary, position_key):
    expected = int(summary["images"])
    if len(rows) != expected or sorted(int(r[position_key]) for r in rows) != list(range(expected)):
        raise ValueError("Missing or duplicated per-image result positions")
    for method in ["baseline", "calibrated"]:
        for key in ["absrel", "rmse_m", "delta1"]:
            value = float(np.mean([float(r[f"{method}_{key}"]) for r in rows]))
            if not np.isclose(value, summary[method][key], atol=1e-12, rtol=1e-10):
                raise ValueError(f"Per-image CSV differs from summary: {method}/{key}")


def main():
    import cv2
    import h5py
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    root = Path(__file__).resolve().parents[2]
    if not (root / "part2_reproduction").is_dir():
        raise RuntimeError("Place in proj3_team/part3_improvement/scripts/")
    results = root / "part3_improvement/results"
    experiment = results / "scene_cv_5fold/scale_absrel_v1"
    parameter_path = experiment / "final_scale/scale.json"
    parameters = json.loads(parameter_path.read_text())
    test = json.loads((experiment / "test/test_summary.json").read_text())
    cv_path = experiment / "cross_validation/summary.json"
    development = json.loads(cv_path.read_text())
    if file_hash(parameter_path) != test["final_scale_sha256"]:
        raise ValueError("Final scale changed after test evaluation")
    if file_hash(cv_path) != parameters["cv_summary_sha256"]:
        raise ValueError("Cross-validation summary changed after freezing")
    if file_hash(results / "nyu_development/raw_predictions.h5") != parameters["inputs"]["development_cache_sha256"]:
        raise ValueError("Development predictions changed")
    folds_path = results / "scene_cv_5fold/folds.json"
    if file_hash(folds_path) != parameters["inputs"]["folds_sha256"]:
        raise ValueError("Scene folds changed")
    plan = json.loads(folds_path.read_text())
    if not test["baseline_verified"] or test["images"] != 654 or parameters["fit_images"] != 795:
        raise ValueError("Expected verified scene-CV full-development test results")
    scale = float(parameters["scale"])
    if scale != test["scale"] or parameters["protocol"]["pixel_sampling"]:
        raise ValueError("Unexpected final scale or fitting protocol")
    oof = development["out_of_fold"]
    test_rows = read_rows(experiment / "test/test_per_image.csv")
    oof_rows = read_rows(experiment / "cross_validation/out_of_fold_per_image.csv")
    verify_rows(test_rows, test, "test_position")
    verify_rows(oof_rows, oof, "development_position")
    by_fold = {int(f["fold_id"]): f for f in development["folds"]}
    for row in oof_rows:
        if float(row["scale"]) != by_fold[int(row["fold_id"])]["scale"]:
            raise ValueError("OOF row has the wrong fold-specific scale")
    original = root / "part2_reproduction/results/nyu"
    original_summary = json.loads((original / "summary.json").read_text())
    if file_hash(original / "predictions.h5") != test["raw_test_predictions_sha256"]:
        raise ValueError("Raw test predictions changed")

    figures = experiment / "visuals"
    application = experiment / "application"
    docs = root / "part3_improvement/docs"
    for directory in [figures, application, docs]:
        directory.mkdir(parents=True, exist_ok=True)
    ablation = []
    for name, group in [("scene_out_of_fold", oof), ("test", test)]:
        for method in ["baseline", "calibrated"]:
            factor = "1" if method == "baseline" else (
                "fold-specific (fit on other four folds)" if name == "scene_out_of_fold" else repr(scale)
            )
            ablation.append({"split": name, "images": group["images"], "method": method,
                             "scale": factor, **group[method]})
    with (figures / "ablation.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(ablation[0]))
        writer.writeheader()
        writer.writerows(ablation)

    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.8), layout="constrained")
    x = np.arange(2)
    groups = [oof, test]
    axes[0].bar(x - .18, [g["baseline"]["absrel"] for g in groups], .36, label="Original")
    axes[0].bar(x + .18, [g["calibrated"]["absrel"] for g in groups], .36, label="Calibrated")
    axes[0].set_xticks(x, ["Scene-held-out OOF\n795 development images", "Final-scale test\n654 images"])
    axes[0].set_ylabel("AbsRel (lower is better)")
    axes[0].set_ylim(bottom=0)
    axes[0].legend()
    axes[0].set_title("OOF uses fold scales; test uses one refitted scale")
    a = np.array([float(r["baseline_absrel"]) for r in test_rows])
    b = np.array([float(r["calibrated_absrel"]) for r in test_rows])
    for flag, color, label in [(True, "#238b45", "Improved"), (False, "#d95f02", "Not improved")]:
        mask = (b < a) == flag
        axes[1].scatter(a[mask], b[mask], s=13, alpha=.6, c=color, label=label)
    upper = max(a.max(), b.max()) * 1.05
    axes[1].plot([0, upper], [0, upper], "k--", linewidth=1)
    axes[1].set(xlim=(0, upper), ylim=(0, upper), xlabel="Original AbsRel",
                ylabel="Calibrated AbsRel", title="654 test images; below line = improved")
    axes[1].set_aspect("equal", adjustable="box")
    axes[1].legend()
    fig.savefig(figures / "quantitative_summary.png", dpi=160)
    plt.close(fig)

    fold_records = sorted(development["folds"], key=lambda f: f["fold_id"])
    fold_scales = [f["scale"] for f in fold_records]
    fig, ax = plt.subplots(figsize=(8.2, 3.8), layout="constrained")
    ax.plot(range(5), fold_scales, "o-", label="Scale fitted on other four folds")
    ax.axhline(scale, color="#238b45", linestyle="--", label=f"795-image refit: {scale:.6f}")
    ax.axhline(1, color="gray", linestyle=":", label="Unchanged prediction: s=1")
    for k, value in enumerate(fold_scales):
        ax.annotate(f"{value:.6f}", (k, value), xytext=(0, 10), textcoords="offset points",
                    ha="center", fontsize=8)
    ax.set(xticks=range(5), xlabel="Held-out fold (zero-based)", ylabel="Global scale",
           ylim=(.9, 1.02), title="Fold-scale stability; final scale is refitted, not averaged")
    ax.legend(loc="upper right", fontsize=8)
    fig.savefig(figures / "fold_scale_stability.png", dpi=160)
    plt.close(fig)

    source_path = "/data/disk1/shared/aiaa3201/project3_depth/nyu_depth_v2_labeled.mat"
    manifest = []
    with h5py.File(source_path, "r") as src, h5py.File(original / "predictions.h5", "r") as pred:
        for case in select_cases(test_rows):
            row = case["row"]
            pos, index = int(row["test_position"]), int(row["nyu_index_0based"])
            if int(pred["nyu_index_0based"][pos]) != index:
                raise ValueError("Case index differs from prediction cache")
            rgb = src["images"][index].transpose(2, 1, 0).copy()
            gt = src["depths"][index].T
            raw = pred["depth_m"][pos].astype(np.float64)
            filename = f"case_{case['tags'][0]}_nyu_{index}.png"
            draw_case(plt, rgb, gt, raw, raw * scale, row, case["tags"], figures / filename)
            manifest.append({"file": filename, "tags": case["tags"], **row})
            print("Saved figure:", filename, flush=True)
        selected, selection = choose_application(test_rows, src)
        index, position = int(selected["nyu_index_0based"]), int(selected["test_position"])
        if int(pred["nyu_index_0based"][position]) != index:
            raise ValueError("Application index differs from prediction cache")
        rgb = src["images"][index].transpose(2, 1, 0).copy()
        gt = src["depths"][index].T.copy()
        raw = pred["depth_m"][position].astype(np.float64)
    (figures / "case_manifest.json").write_text(json.dumps({
        "selection": "Fixed post-test ranking; selected extremes do not estimate prevalence",
        "cases": manifest,
    }, indent=2))
    calibrated = raw * scale
    blurred = cv2.GaussianBlur(rgb, (0, 0), BLUR_SIGMA_PX)
    base_alpha, cal_alpha, gt_alpha = blur_alpha(raw), blur_alpha(calibrated), blur_alpha(gt)
    baseline_effect = blend_blur(rgb, blurred, base_alpha)
    calibrated_effect = blend_blur(rgb, blurred, cal_alpha)
    reference_effect = blend_blur(rgb, blurred, gt_alpha)
    images = [rgb, baseline_effect, calibrated_effect, reference_effect]
    titles = ["RGB", "Blur using original depth", "Blur using calibrated depth",
              "Blur using GT depth (synthetic reference)"]
    fig, axes = plt.subplots(2, 2, figsize=(11, 8.7), layout="constrained")
    for ax, image, title in zip(axes.flat, images, titles):
        ax.imshow(image)
        ax.set_title(title)
        ax.axis("off")
    fig.suptitle(f"Depth-aware background blur | test NYU index {index}\n"
                 "Same settings: focus 2 m; transition 1 m; Gaussian sigma 12 px.\n"
                 "GT-depth effect is a synthetic reference, not a photographed target.", fontsize=11)
    fig.savefig(application / "application_comparison.png", dpi=150)
    plt.close(fig)
    for filename, image in zip(["rgb.png", "blur_baseline.png", "blur_calibrated.png",
                                "blur_gt_reference.png"], images):
        if not cv2.imwrite(str(application / filename), cv2.cvtColor(image, cv2.COLOR_RGB2BGR)):
            raise RuntimeError(f"Could not save {filename}")
    np.save(application / "depth_original_m.npy", raw.astype(np.float32))
    np.save(application / "depth_calibrated_m.npy", calibrated.astype(np.float32))

    print("Encoding application demo with identical focus trajectories...", flush=True)
    video_path = application / "application_demo.mp4"
    height, width = rgb.shape[:2]
    fps, frames = 15, 120
    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), fps,
                             (width * 3, height + 96))
    if not writer.isOpened():
        raise RuntimeError("MP4 encoder failed to open; PNG outputs were saved")
    focuses = np.r_[np.linspace(1, 4, frames // 2), np.linspace(4, 1, frames // 2)]
    try:
        for focus in focuses:
            left = blend_blur(rgb, blurred, blur_alpha(raw, focus))
            right = blend_blur(rgb, blurred, blur_alpha(calibrated, focus))
            canvas = np.zeros((height + 96, width * 3, 3), np.uint8)
            canvas[48:48 + height] = cv2.cvtColor(np.hstack([rgb, left, right]), cv2.COLOR_RGB2BGR)
            for col, label in enumerate(["RGB", "Original-depth blur", "Calibrated-depth blur"]):
                cv2.putText(canvas, label, (col * width + 16, 31), cv2.FONT_HERSHEY_SIMPLEX,
                            .7, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(canvas, f"Same focus: {focus:.2f} m | transition: 1 m | sigma: 12 px | "
                        f"test NYU index {index}", (16, height + 78), cv2.FONT_HERSHEY_SIMPLEX,
                        .65, (255, 255, 255), 1, cv2.LINE_AA)
            writer.write(canvas)
    finally:
        writer.release()
    cap = cv2.VideoCapture(str(video_path))
    decoded = 0
    while True:
        ok, _ = cap.read()
        if not ok:
            break
        decoded += 1
    cap.release()
    if decoded != frames:
        raise RuntimeError(f"Video frame check failed: {decoded}/{frames}")
    mask = valid_mask(gt)
    app_metrics = {
        "alpha_mae_original": float(np.mean(np.abs(base_alpha[mask] - gt_alpha[mask]))),
        "alpha_mae_calibrated": float(np.mean(np.abs(cal_alpha[mask] - gt_alpha[mask]))),
        "definition": "Mean absolute difference from GT-derived blend weights on course-valid "
                      "pixels in one selected test image; not a general perceptual metric",
    }
    efficiency = benchmark_scale(raw, scale)
    (application / "efficiency.json").write_text(json.dumps({
        "scale_operation": efficiency,
        "original_model_efficiency_from_teammate": original_summary["efficiency"],
        "note": "These are separate measurements, not a measured end-to-end latency sum",
    }, indent=2))
    (application / "metadata.json").write_text(json.dumps({
        "selection": selection, "nyu_index_0based": index, "test_position": position,
        "scale": scale, "final_scale_sha256": test["final_scale_sha256"],
        "focus_m": FOCUS_M, "transition_m": TRANSITION_M, "gaussian_sigma_px": BLUR_SIGMA_PX,
        "formula": "alpha=clip((depth-focus)/transition,0,1); "
                   "output=(1-alpha)*RGB+alpha*GaussianBlur(RGB)",
        "depth_handling": "Raw metric depth; no evaluation clipping before application",
        "video": {"fps": fps, "frames": frames, "decoded_frames_verified": decoded,
                  "focus_sweep_m": [1, 4, 1]}, "proxy_metrics": app_metrics,
    }, indent=2))

    table = "\n".join(f"| {r['split']} | {r['method']} | {r['scale']} | {r['absrel']:.6f} | "
                      f"{r['rmse_m']:.6f} | {r['delta1']:.6f} |" for r in ablation)
    fold_table = "\n".join(f"| {f['fold_id']} | {f['fit_images']} | {f['held_out']['images']} | "
                           f"{f['scale']:.8f} | {f['held_out']['baseline']['absrel']:.6f} | "
                           f"{f['held_out']['calibrated']['absrel']:.6f} |" for f in fold_records)
    case_table = "\n".join(f"| {', '.join(c['tags'])} | {c['nyu_index_0based']} | "
                           f"{float(c['baseline_absrel']):.4f} | {float(c['calibrated_absrel']):.4f} |"
                           for c in manifest)
    note = f"""# 5.3 场景分组五折验证与全局尺度校准

## 方法与协议

保持 UniDepthV2 ViT-S 的权重与预处理不变，只将原始米制深度乘以一个统一尺度。
795 张开发图按 scenes 字段归属于 249 个场景，其中 229 个场景包含多张开发图片。
场景名称先按字典序排序，再以 PCG64(42) 打乱；按图片数稳定降序排序。
依次将整个场景分配给当前 (图片数, 场景数, 组编号) 最小的组，编号 0–4；同场景不跨组。
官方训练与测试划分的共享场景数记录为 {plan.get('official_train_test_shared_scene_count', '未记录')}。

每折只用其余四折的全部有效像素拟合一个尺度，在留出场景上评测。
目标为逐图等权的裁剪后 AbsRel，无像素抽样；固定范围 [0.5,2]，65 点几何网格及三轮局部 17 点细化，包含 s=1。
搜索为有限网格数值搜索，不声称解析全局最优。所有 795 张留出图片合并后逐图等权平均，不简单平均五折均值。
固定规则后，用全部 795 张开发图重新拟合唯一最终尺度 s={scale:.12f}，并在测试前冻结该参数。
最终尺度由全开发集重新拟合，不取五折尺度的平均。全开发集 fit AbsRel={parameters['fit_absrel']:.6f} 是拟合分数。
本方法使用开发图真值进行监督校准，应描述为“预训练模型加开发集尺度校准”，不能将校准后方法称为完全未适配的 zero-shot。

## 五折留出结果

| 留出折 | 拟合图片 | 留出图片 | 该折尺度 | 原始 AbsRel | 校准 AbsRel |
|---|---:|---:|---:|---:|---:|
{fold_table}

## 汇总与单组件消融

预测尺寸 480×640；裁剪 [45:471,41:601]；真值有效范围 0.001<gt<10 米。
先乘尺度，再将预测裁剪至 [0.001,10] 米；所有指标均使用完整有效像素，按图片等权汇总。
δ1 条件为 max(pred/gt,gt/pred)<1.25。s=1 与开启尺度校准构成单组件消融。
OOF 校准行使用对应折尺度；测试行使用全开发集重新拟合的固定尺度。

| 划分 | 方法 | 尺度 | AbsRel ↓ | RMSE（米）↓ | δ1 ↑ |
|---|---|---|---:|---:|---:|
{table}

场景留出 OOF AbsRel 相对降低 {-oof['absrel_change_percent']:.2f}%。
测试集 AbsRel 降低 {test['absrel_reduction_percent']:.2f}%，RMSE 降低 {test['rmse_reduction_percent']:.2f}%，
δ1 提高 {test['delta1_gain_percentage_points']:.3f} 个百分点。
逐图 AbsRel：{test['per_image_absrel']['improved']} 张改善、{test['per_image_absrel']['worsened']} 张变差、
{test['per_image_absrel']['unchanged']} 张不变；整体收益不代表每幅图都受益。
统一正尺度保持深度排序和空间边界位置，不能恢复缺失结构、修复边缘形状或证明视频更稳定。

## 困难与退化案例

按测试集指标固定排序，选取中位样本、最大改善、校准后最困难三张及最大退化三张，并合并重复图片。
这些是事后分析样本，不参与尺度拟合，也不代表各类错误的发生率。
图展示整图，指标来自课程裁剪；深度共享 0–10 米色条，误差共享 0–2 米色条。
以下只记录数值，视觉错误类别仍需逐图检查后撰写。

| 选择理由 | NYU 零基索引 | 原始 AbsRel | 校准 AbsRel |
|---|---:|---:|---:|
{case_table}

## 应用：深度感知背景虚化

使用测试图 NYU 零基索引 {index}，按固定深度覆盖与中位误差规则选择，见 application/metadata.json。
选择发生在固定尺度评测之后，仅用于定性演示，不用于调整参数。
原始与校准方法共用焦平面 2 米、过渡带 1 米、Gaussian sigma 12 像素。
alpha=clip((depth-focus)/transition,0,1)，将原图与高斯模糊图按 alpha 混合；应用使用未做评测裁剪的米制深度。
视频中两种方法共用 1→4→1 米焦平面轨迹，{frames} 帧、{fps} fps，已逐帧解码核验。
GT 深度虚化只是合成参考，不是真实拍摄的目标效果。该图的 alpha MAE：
原始 {app_metrics['alpha_mae_original']:.6f}，校准 {app_metrics['alpha_mae_calibrated']:.6f}。
该代理指标只度量选定图像有效区域的混合权重差异，不代表一般感知质量。简单高斯混合没有遮挡处理，轮廓处可能出现晕染。

## 效率与可复现性

CPU float32 全帧尺度乘法预热 20 次、测量 200 次，预分配输出；中位耗时 {efficiency['median_ms']:.6f} 毫秒，
P95 {efficiency['p95_ms']:.6f} 毫秒，额外输出缓冲 {efficiency['extra_depth_buffer_bytes']} 字节。
CPU：{efficiency['cpu']}。不含内存分配、模型推理、GPU 传输、I/O、虚化或视频编码。
原始模型 GPU 时间和峰值显存来自队友运行，另存 application/efficiency.json；二者不能直接相加并声称实测端到端性能。
开发预测使用当前环境，测试使用队友缓存；四图跨环境抽查接近，但没有证明全部预测跨环境逐值一致。
原始测试指标已与队友 CSV 和汇总逐图核对一致。参数、折划分和缓存文件由测试输出中的哈希关联。

## 协议修订记录与后续工作

此前 600/195 随机图片划分仅作探索性实验，且已经查看过其测试成绩；随后因同场景重叠问题改为场景分组验证。
应如实记录这一修订顺序，不能追溯宣称场景方案在首次查看测试集前已经固定。
本次方案没有利用测试真值拟合尺度；也未核实预训练数据与 NYU 无重叠。
尚需人工检查图片、撰写分类失败分析、完善引用与最终课程报告、仓库 README 和 depth_results.zip。
原示例视频 70 帧与作业要求 100 帧的差异仍需教师确认；本应用演示不替代指定视频的对比。

本实验输出根目录：results/scene_cv_5fold/scale_absrel_v1/。
其中 cross_validation/ 为场景留出结果，final_scale/ 为冻结参数，test/ 为测试指标，visuals/ 为图表，application/ 为应用。
复现脚本：prepare_nyu_development.py → build_scene_folds.py → scene_cv_absrel_scale.py cv →
scene_cv_absrel_scale.py freeze → evaluate_scene_cv_scale.py → make_scene_cv_demo.py。
"""
    note_path = docs / "scene_cv_scale_results_zh.md"
    note_path.write_text(note, encoding="utf-8")
    if file_hash(parameter_path) != test["final_scale_sha256"]:
        raise ValueError("Final scale changed during rendering")
    print("\nAPPLICATION PROXY RESULTS (one selected test illustration)", flush=True)
    print(json.dumps(app_metrics, indent=2), flush=True)
    print("Application NYU index:", index, flush=True)
    print("CPU scale median ms:", efficiency["median_ms"], flush=True)
    print("Verified video frames:", decoded, flush=True)
    print("COMPLETE: scene-CV figures, ablation, application and notes saved.", flush=True)
    print("Figures:", figures, flush=True)
    print("Application:", application, flush=True)
    print("Notes:", note_path, flush=True)


if __name__ == "__main__":
    main()


