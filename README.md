# Project 3 Reproduction Sources

独立复现包，包含课程实验脚本、新主方法及旧集成的冻结权重、场景五折、历史全局尺度和 CVPR LaTeX 源文件。演示结果见另附的 `depth_results.zip`。

## 课程服务器

使用 Python 3.10、CUDA、PyTorch 2.7.1+cu118 及匹配的 torchvision。环境快照在 `environment/`，其中 baseline lock 是早期环境记录，完整当前包清单是 camera-run。运行需要 numpy、scipy、h5py、OpenCV、matplotlib 和相应模型仓库依赖。WLS 变体另需 OpenCV contrib。运行路径预设为课程服务器的数据和权重位置。

共享数据根目录 `/data/disk1/shared/aiaa3201/project3_depth/` 下需要 `MiddEval3/trainingQ`、`nyu_depth_v2_labeled.mat`、`splits.mat`、`davis_rollercoaster.mp4`。基础权重在同级 `checkpoints/`，包含 `unidepth_v2_vits14`、`depth_anything_v2_small/depth_anything_v2_vits.pth` 和 `video_depth_anything_small/video_depth_anything_vits.pth`。UniDepthV2 Small 权重文件 `model.safetensors` 的 SHA-256 是 `93705cb3295dd7476b44911b8a55f5215bf74e8d5eccd27cecdb1b338270a648`。

依赖官方代码，课程服务器现有 `third_party/` 可复用。另建目录时将 [UniDepth](https://github.com/lpiccinelli-eth/UniDepth) 的 `8d8cfe4c7ee15297099983607febf0d4f32eb3d6` 放到 `third_party/UniDepth`，将 [Video Depth Anything](https://github.com/DepthAnything/Video-Depth-Anything) 的 `4f5ae23172ba60fd7bc11ef671cca678842c7072` 放到 `third_party/Video-Depth-Anything`，并在 `third_party/dav2_runtime/` 放置可导入的官方 [Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2) `depth_anything_v2` 模块。基准脚本读取第三方 Git 提交号，请保留 UniDepth 克隆的 Git 元数据。数据准备来源为课程手册中的 Middlebury trainQ、NYU 官方划分及 VDA 示例视频链接。

## 训练和评分

在项目根目录运行。若要重训，先在独立副本中移走相机特征实验的冻结结果目录；既有脚本会复用同名折权重，并在 CV 后写入最终模型。归档结果用于审计，保留原文件。

```bash
python part1_baseline/scripts/stereo.py
python part1_baseline/scripts/video.py
python part2_reproduction/scripts/evaluate_nyu.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 python -u part3_improvement/scripts/run_camera_features.py all
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 python -u part3_improvement/scripts/evaluate_camera_features.py
python -u part3_improvement/scripts/check_camera_video.py
```

评估入口同时复用现有旧集成全 654 图缓存 `part3_improvement/results/deployment_batched_v1/predictions.h5`。已完成实验的服务器目录包含该缓存以及本轮开发和测试缓存。重建旧集成的效率记录和缓存时，先运行 `part3_improvement/scripts/benchmark_pipeline.py`，再运行 `part3_improvement/scripts/evaluate_batched_deployment.py`。后者需要旧集成的缓存对照 `scene_cv_5fold/fused_refiner_v2/test/predictions.h5`。既有缓存位置及哈希见演示包。演示包含完整指标、70 帧视频浮点输出、双目和代表性 NYU 预测。旧集成的单图入口是 `part3_improvement/scripts/infer_optimized_depth.py --preset ensemble`。

## 报告

在 `report_source/` 中运行 `latexmk -pdf main.tex` 或 `tectonic main.tex`。提交前在 `repository.tex` 填写公开仓库链接，并在 `authors.tex` 填写作者。CVPR 样式来自 [官方 author kit](https://github.com/cvpr-org/author-kit)。
