# Monocular Metric Depth and Video Consistency

**Xi WANG and Wenfei YANG · AIAA 3201, Project 3**

We estimate indoor metric depth with a frozen UniDepthV2 ViT-S model. One RGB forward pass provides the depth, focal lengths and internal features. A camera scale and a 5,507-parameter spatial head reduce AbsRel from **0.114549 to 0.086806** on the 654 official NYU test images. The project also evaluates Middlebury stereo, compares image and video depth on a 70-frame clip, and applies predicted depth to background blur.

![Metric depth pipeline with camera scale and spatial correction](report_source/figures/pipeline.png)

[Final report](Project_3_Report.pdf) · [Results and ablations](RESULTS.md) · [Stereo example](report_source/figures/stereo.png) · [Video comparison](report_source/figures/video.jpg) · [Background blur](report_source/figures/application.jpg) · [Failure cases](report_source/figures/failure_cases.jpg)

## Environment

The metric-depth experiments used Python 3.10, CUDA, PyTorch 2.7.1+cu118 and matching torchvision. The scripts use NumPy, SciPy, h5py, OpenCV and Matplotlib, together with the model dependencies below. See `environment/camera-run.json` for the measured environment and `environment/baseline-requirements-lock.txt` for the earlier baseline. The WLS stereo comparison also requires OpenCV contrib.

## Data and pretrained weights

The course scripts read shared files under `/data/disk1/shared/aiaa3201/`. On another machine, configure the corresponding data and weight paths in the scripts.

| Location under the shared directory | Required files |
|---|---|
| `project3_depth/` | Middlebury `MiddEval3/trainingQ` with its calibration and disparity files, NYU `nyu_depth_v2_labeled.mat` and official `splits.mat`, and the course clip `davis_rollercoaster.mp4` |
| `checkpoints/` | `unidepth_v2_vits14/`, `depth_anything_v2_small/depth_anything_v2_vits.pth`, and `video_depth_anything_small/video_depth_anything_vits.pth` |

The SHA-256 of the UniDepthV2 Small base checkpoint (`model.safetensors`) is `93705cb3295dd7476b44911b8a55f5215bf74e8d5eccd27cecdb1b338270a648`. Our frozen correction head is included at `part3_improvement/results/camera_feature_refiner_v1/final_model.pt`. The earlier ensemble weights and fixed scene folds are also under `part3_improvement/results/`.

Use the course server's existing model checkouts, or place these official implementations in the project tree:

- Clone UniDepth at commit `8d8cfe4c7ee15297099983607febf0d4f32eb3d6` into `third_party/UniDepth`. Keep the Git metadata for the benchmark scripts. [UniDepth](https://github.com/lpiccinelli-eth/UniDepth)
- Clone Video Depth Anything at commit `4f5ae23172ba60fd7bc11ef671cca678842c7072` into `third_party/Video-Depth-Anything`. [Video Depth Anything](https://github.com/DepthAnything/Video-Depth-Anything)
- Place the official importable `depth_anything_v2` package inside `third_party/dav2_runtime/`. [Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2)

## Training and evaluation

Run from the project root in the course environment. Use a separate working copy for retraining. The development scripts reuse existing fold checkpoints and write the final head after cross-validation. Keep a copy of the archived frozen weights before a new fit.

```bash
python part1_baseline/scripts/stereo.py
python part1_baseline/scripts/video.py
python part2_reproduction/scripts/evaluate_nyu.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 python -u part3_improvement/scripts/run_camera_features.py all
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 python -u part3_improvement/scripts/evaluate_camera_features.py
python -u part3_improvement/scripts/check_camera_video.py
```

The comparison evaluator reads the previous ensemble's 654-image cache at `part3_improvement/results/deployment_batched_v1/predictions.h5`. The completed course-server project contains this cache and the development and test predictions. For the older deployment benchmark, run `benchmark_pipeline.py` followed by `evaluate_batched_deployment.py` from the Part 3 scripts. The latter also requires `scene_cv_5fold/fused_refiner_v2/test/predictions.h5` under the Part 3 results directory. Cache paths and hashes are listed in `prediction_cache_references.json` inside the results archive. The older ensemble also provides single-image inference via `infer_optimized_depth.py --image INPUT --out NEW_DIR --preset ensemble`.

## Report and demonstration

The report uses the CVPR author kit. Compile `main.tex` inside `report_source/` with `latexmk -pdf main.tex` or `tectonic main.tex`. The Canvas results archive contains the side-by-side video, application renders, full score tables and representative floating-point predictions. [CVPR author kit](https://github.com/cvpr-org/author-kit)
