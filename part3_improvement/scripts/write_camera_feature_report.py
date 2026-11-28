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
        "raw": "原始 UniDepthV2",
        "scalar": "全局尺度",
        "camera": "逐图相机尺度",
        "old_ensemble": "旧集成",
        "refined": "相机尺度＋非线性特征头",
    }
    lines = [
        "# 5.3 NYU 相机尺度与内部特征校正",
        "",
        f"冻结模型在 654 张官方测试图上的 AbsRel 为 **{new['absrel']:.6f}**，比本轮同次前向的原始 UniDepthV2 降低 **{test['absrel_reduction_vs_raw_percent']:.2f}%**，比旧集成降低 **{test['absrel_reduction_vs_old_percent']:.2f}%**。同机完整推理的中位耗时从旧集成的 {efficiency['old_ensemble']['median_ms']:.2f} ms 降到 {efficiency['nonlinear']['median_ms']:.2f} ms。",
        "",
        "## 方法与协议",
        "",
        "冻结 UniDepthV2 ViT-S。用同一次 RGB 前向产生的预测焦距拟合逐图尺度，再把 256 通道解码特征、64 通道深度分支特征、对数深度和对数置信度拼成 35×46×322 网格。5,507 参数的头预测有界对数残差，经双线性插值后乘到相机校正深度。原始深度前向检查中，首张开发图的特征 hook 开关差异为 0 m。",
        "",
        f"沿用 795 张开发图的 249 场景五折划分，每折 636 图拟合、159 图留出。折内估计相机参数和归一化量。相机拟合每图取 4,096 个有效像素，空间头取前 2,048 个。正式评分用完整有效像素，裁剪 [45:471, 41:601]，GT 严格在 0.001–10 m 内，预测评分前截断，每图等权。",
        "",
        "## 开发集消融",
        "",
        "| 方法 | AbsRel ↓ | RMSE m ↓ | δ₁ ↑ |",
        "|---|---:|---:|---:|",
    ]
    dev_labels = [
        ("原始 UniDepthV2", "raw"),
        ("全局尺度", "scalar"),
        ("旧集成（既有同折记录）", None),
        ("逐图相机尺度", "camera"),
        ("全局尺度＋线性头，强度 0.5", "scalar_linear_0.5"),
        ("全局尺度＋线性头，强度 1.0", "scalar_linear_1.0"),
        ("相机尺度＋线性头，强度 0.5", "linear_0.5"),
        ("相机尺度＋线性头，强度 1.0", "linear_1.0"),
        ("相机尺度＋非线性头，强度 0.5", "nonlinear_0.5"),
        ("相机尺度＋非线性头，强度 1.0", "nonlinear_1.0"),
    ]
    lines += [
        depth_row(label, dev[key] if key else decision["same_fold_prior_ensemble_cv"])
        for label, key in dev_labels
    ]
    contrast = development["contrasts"]
    chosen = cv["selected"]
    lines += [
        "",
        f"按预先固定的 AbsRel 优先规则选中 `{chosen}`。补做的全局尺度＋线性头用于拆分收益。相机尺度相对全局尺度改善了 {contrast['camera minus scalar']['folds_improved']}/5 折，选中头相对相机尺度改善了 {contrast[chosen + ' minus camera']['folds_improved']}/5 折。两种头之间的差异远小于增加内部特征带来的差异。场景配对区间和逐图结果见 `ablation.json` 及逐图文件。",
        "",
        "## 完整流程效率",
        "",
        "| 方法 | 中位 ms/张 ↓ | P95 ms/张 ↓ | 峰值 MiB ↓ |",
        "|---|---:|---:|---:|",
    ]
    for key, label in [
        ("raw", "原始模型"),
        ("camera", "相机尺度"),
        ("linear", "相机＋线性头"),
        ("nonlinear", "相机＋非线性头"),
        ("old_ensemble", "旧集成"),
    ]:
        v = efficiency[key]
        lines.append(
            f"| {label} | {v['median_ms']:.2f} | {v['p95_ms']:.2f} | {v['peak_allocated_mib']:.2f} |"
        )
    lines += [
        "",
        "RTX A6000，12 张固定开发图各测两次，每种配置 3 次预热。包括官方预处理和后处理、基础模型、特征提取和深度修正，排除加载、磁盘 I/O、主机与 GPU 之间的数据传输和评分。",
        "",
        "## 冻结测试",
        "",
        "| 方法 | AbsRel ↓ | RMSE m ↓ | δ₁ ↑ |",
        "|---|---:|---:|---:|",
    ]
    lines += [depth_row(labels[key], m[key]) for key in labels]
    lines += [
        "",
        f"相对旧集成，RMSE 降低 {improvement(old['rmse_m'], new['rmse_m']):.2f}%，δ₁ 提高 {100*(new['delta1']-old['delta1']):.3f} 个百分点。逐图 AbsRel 有 {test['images_improved_vs_old_absrel']} 张改善、{test['images_worsened_vs_old_absrel']} 张退化。定性图使用相同色标，包含中位案例与相对旧集成的改善和退化案例。",
        "",
        f"在 795 张开发图重训并冻结结构、权重及强度 {frozen['alpha']:.1f}。先生成并校验全部 654 张预测，再读取测试深度真值评分。旧集成列使用项目内现有预测缓存，以同一评分函数重算。先前测试结果及交接文档的历史成绩在本轮前已知，本轮选型使用开发集。",
        "",
        "## 景深应用与视频诊断",
        "",
        "| 深度方案 | 654 图 Alpha MAE ↓ | 654 图渲染 MAE ↓ | NYU 959 Alpha MAE ↓ |",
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
        "景深渲染沿用焦点 2 m、过渡 1 m、Gaussian σ=12 像素及背景归一化卷积。Alpha 和渲染误差均以真值深度生成的合成参考为准。",
        "",
        f"课程视频共 {video['frames']} 帧。逐图尺度相邻帧变化的中位数为 {video['adjacent_scale_change_median_percent']:.3f}%，P95 为 {video['adjacent_scale_change_p95_percent']:.3f}%。在固定光流掩膜上，原始 UniDepthV2 的相邻帧对数深度误差为 {err['raw']:.6f}，相机尺度校正后为 {err['camera']:.6f}。这一诊断只针对相机尺度，视频无深度真值。视频部分继续使用既有 VDA 和光流方案，Middlebury 沿用已验证的双目结果。",
        "",
        "## 复现与产物",
        "",
        "在课程服务器的 `proj3_team` 根目录及 `project3_51` 环境执行以下入口。脚本复用项目内现有场景划分、数据路径和原模型。重训使用新的结果目录，以保留冻结产物。",
        "",
        "```bash",
        "python -u part3_improvement/scripts/run_camera_features.py all",
        "python -u part3_improvement/scripts/evaluate_camera_features.py",
        "python -u part3_improvement/scripts/check_camera_video.py",
        "```",
        "",
        "归档包含冻结模型、协议、统计、逐图分数、定性图和运行脚本。服务器结果目录另存开发缓存 `development.h5` 和正式预测 `test_predictions.h5`，哈希见对应汇总文件。",
        "",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(report(args.results), encoding="utf-8")
