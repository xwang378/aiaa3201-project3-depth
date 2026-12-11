# Monocular Metric Depth and Video Consistency (V4)

**Xi WANG and Wenfei YANG · AIAA 3201, Project 3**

We present a real-time two-stage V4 system built on **UniDepthV2 ViT-S** (`480×640` RGB → `490×644` encoder grid, FP16) that simultaneously resolves the frozen-feature metric ceiling and the Kinect fine-tuning blur trap. **Stage 1** injects zero-initialized, algebraically mergeable rank-8 LoRA (465,928 params, 1.36% of the 34.18M backbone, 60 linear layers) into ViT blocks 8–11 and the geometric/camera decoder while *strictly freezing* all high-resolution upsampling convolutions (`ups.0–2`, `to_depth_hr`) and supervising with composite metric loss plus scale-invariant **Synthetic-Edge Self-Distillation**. Trained with depth loss only (zero intrinsics GT), Stage 1 emergently self-calibrates UniDepthV2's camera module onto the true Kinect focal length (`fx`: mean `546.6 ± 91.0` → **`518.4 ± 5.8 px`**, median `572.6` → **`518.1 px`** vs. true `518.86 px`) and merges in-place (`0.0 ms` overhead, `9.54e-7 m` FP32 equivalence). **Stage 2** skips guided residual upsampling and runs **Direct Vectorized Sparse Plateau-Anchor Snapping** in **`+1.57 ms`** (`18.5×` speedup, underflow-guarded at `1e-20`) strictly on co-located depth-jump and RGB-contour bands (`3.48%` of test pixels), reaching **`33.72 ms` (29.7 FPS)** at `544.1 MiB` peak VRAM on an RTX A6000.

On the locked official 654-image NYU Depth V2 test split (zero test-time alignment, SHA-256 `770e224da3ba07d0...`), **Ours v4** improves over v1 and v3 on **all 8 metrics** and over zero-shot raw UniDepthV2 on **7 of 8 metrics**: AbsRel `0.114549` → **`0.079071`** (`-30.97%` vs. raw, `-8.46%` vs. v3), RMSE `0.3989` → **`0.3260 m`**, δ1 `89.225%` → **`94.453%`**, Depth Pro Boundary F1 `0.3674` → **`0.4318`**, 3D Flying-Pixel Ratio `0.2601` → **`0.2441`**, and depth-aware bokeh αMAE `0.08541` → **`0.06083`**, while keeping Flat-Texture Gradient at **`0.00363`** (lower than v1 `0.00369`, v3 `0.00365`, and `-30.52%` vs. naive RGB guided filter on 652/654 images; zero-shot raw is `0.00338`). The repository also includes our Middlebury Stereo v3 evaluation (`15 trainQ` pairs, HH4 `-3.33%` MAE at fixed coverage) and `davis_rollercoaster.mp4` 70-frame relative-depth video consistency comparison (DA V2-Small vs. VDA-Small + half-resolution optical-flow fusion, `-6.76%` warp error).

![V4 Real-Time Two-Stage Pipeline](figures/pipeline_v4.png)

[Full Verified Results & Ablations](RESULTS.md) · [Dual-CV & Focal Calibration](figures/dual_cv_progression_v4.png) · [Edge & Anti-Texture-Copy](figures/edge_and_texture_v4.jpg) · [3D Point Cloud](figures/pointcloud_3d_v4.jpg) · [Hard-Case Audit](figures/failure_cases_v4.jpg) · [Background Blur](figures/application_v4.jpg) · [Middlebury Stereo](figures/stereo.png) · [Video Consistency](figures/video.jpg) · [Supplemental Figures](figures/extra)

## Repository Structure

```text
.
├── README.md                          # Project overview, setup, and reproduction guide
├── RESULTS.md                         # Complete verified NYU, Middlebury, and video tables
├── environment/                       # Exact GPU runtime versions and pip lockfile
├── figures/                           # 8 core figures + figures/extra/ (6 supplemental figures)
├── part1_baseline/scripts/            # Middlebury SGBM stereo & 70-frame rollercoaster video baselines
├── part2_reproduction/scripts/        # Official zero-shot UniDepthV2 ViT-S NYU reproduction
└── part3_improvement/
    ├── lora_v4/                       # Ours V4 code, final_lora_v4.pt (3.83 MB), infer_v4.py, & JSON summaries
    ├── edge_aware_v2/                 # Stage 2 boundary metrics & gate reference module
    ├── stage1_upgrade_v3/             # Fast vectorized Stage 2 module & historical v3 ablation artifacts
    ├── scripts/                       # Supplementary stereo (HH4) & video optical-flow fusion scripts
    └── results/                       # Fixed 5-fold splits (folds.json) & historical v1/v2 references
```

## Dependencies & Environment

All GPU experiments were verified on an NVIDIA RTX A6000 with **Python 3.10**, **CUDA**, **PyTorch 2.7.1+cu118**, **torchvision 0.22.1+cu118**, **NumPy 1.26.4**, **SciPy 1.13.1**, **h5py 3.11.0**, **OpenCV 4.10.0**, **einops**, and **Matplotlib**. See `environment/camera-run.json` for exact versions and install the baseline packages with:

```bash
pip install -r environment/baseline-requirements-lock.txt
```

(The optional WLS stereo comparison requires `opencv-contrib-python`.)

Place these official upstream repositories under `third_party/` (or reuse the course server checkouts):
- [UniDepth](https://github.com/lpiccinelli-eth/UniDepth) at commit `8d8cfe4c7ee15297099983607febf0d4f32eb3d6` → `third_party/UniDepth`
- [Video Depth Anything](https://github.com/DepthAnything/Video-Depth-Anything) at commit `4f5ae23172ba60fd7bc11ef671cca678842c7072` → `third_party/Video-Depth-Anything`
- [Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2) importable `depth_anything_v2` package → `third_party/dav2_runtime/`

## Data Preparation & Model Weights

The scripts default to the shared course directories `/data/disk1/shared/aiaa3201/project3_depth` and `/data/disk1/shared/aiaa3201/checkpoints/unidepth_v2_vits14`. On any other machine, set `PROJECT3_DATA_DIR`, `PROJECT3_WEIGHTS_DIR`, and `PROJECT3_OUT_DIR` (or pass CLI arguments to `infer_v4.py`).

| Asset | Location / SHA-256 | Notes |
|---|---|---|
| **Datasets** | `$PROJECT3_DATA_DIR/` | Middlebury `MiddEval3/trainingQ` (15 pairs + `calib.txt` + `disp0GT.pfm`), NYU Depth V2 `nyu_depth_v2_labeled.mat` + `splits.mat` (795 `trainNdxs`, 654 `testNdxs`), and `davis_rollercoaster.mp4` (70 frames, 24 fps) |
| **Pretrained UniDepthV2 ViT-S** | `$PROJECT3_WEIGHTS_DIR/model.safetensors` | Base SHA-256 `93705cb3295dd7476b44911b8a55f5215bf74e8d5eccd27cecdb1b338270a648` |
| **Pretrained Video Checkpoints** | `checkpoints/depth_anything_v2_small/` & `video_depth_anything_small/` | Official relative-depth Small checkpoints for Part 1 & Part 2 video comparison |
| **Ours V4 Merged-Ready LoRA (3.83 MB)** | `part3_improvement/lora_v4/final_lora_v4.pt` | **Included in this repo.** 465,928 params (1.36%), SHA-256 `7c8a1d7814d5ba6b60f26301e6137acba1ca76d8d2869dac2e9c5424ca982ac8` |
| **Historical Reference Weights** | `part3_improvement/stage1_upgrade_v3/final_stage1_v3.pt` & `part3_improvement/results/camera_feature_refiner_v1/final_model.pt` | Included for full v1 → v3 → v4 ablation traceability alongside fixed 5-fold scene splits (`part3_improvement/results/scene_cv_5fold/folds.json`) |

## Training, Evaluation & Inference Commands

Run all commands from the repository root:

```bash
# Optional path overrides outside the course server
export PROJECT3_DATA_DIR=/path/to/project3_depth
export PROJECT3_WEIGHTS_DIR=/path/to/unidepth_v2_vits14
export PROJECT3_OUT_DIR=./outputs_v4

# Part 1 & Part 2: Middlebury stereo, 70-frame rollercoaster video, raw NYU reproduction
python part1_baseline/scripts/stereo.py
python part1_baseline/scripts/video.py
python part2_reproduction/scripts/evaluate_nyu.py

# Supplementary stereo (HH4 fixed-coverage) & video (half-res Farnebäck flow fusion) evaluations
python part3_improvement/scripts/stereo_multidirectional.py
python part3_improvement/scripts/video_flow_halfres.py

# Part 3 (Ours V4): Unit tests + Fold-0 boundary-preservation ablation (dev-only)
python -u part3_improvement/lora_v4/test_lora_v4.py
python -u part3_improvement/lora_v4/test_lora_sharp.py

# Part 3 (Ours V4): Full 10-fold Dual-CV (249 unseen scenes + 27 unseen room types) + A6000 E2E timing
python -u part3_improvement/lora_v4/run_lora_v4_dual_cv.py

# Part 3 (Ours V4): Single full-795 refit, SHA-256 lock (zero test GT pre-read), & locked 654-image test scoring
# Public clones reproduce zero-shot Raw and full V4 end-to-end; side-by-side historical v1_bilinear scoring
# automatically activates when the course-server v1 cache (test_predictions.h5) is present and verified.
python -u part3_improvement/lora_v4/run_final_locked_test_v4.py

# Single-image inference + depth-aware background blur using included final_lora_v4.pt
python part3_improvement/lora_v4/infer_v4.py \
    --image path/to/rgb.png \
    --out ./demo_v4_out \
    --weights "$PROJECT3_WEIGHTS_DIR" \
    --lora part3_improvement/lora_v4/final_lora_v4.pt

# Regenerate report figures, extra analysis figures & dynamic MP4 application demos
# (JSON-backed figures run out of the box; pixel-overlay figures and MP4 demos read visual_bundle_v4.npz produced by run_final_locked_test_v4.py)
python part3_improvement/lora_v4/build_v4_figures.py
python part3_improvement/lora_v4/build_extra_v4_figures.py
python part3_improvement/lora_v4/visualize_v4_demos.py \
    --bundle part3_improvement/results/lora_v4/final_test/visual_bundle_v4.npz \
    --out part3_improvement/results/lora_v4/demos
```

### Key V4 Modules (`part3_improvement/lora_v4/`)
- `lora_unidepth.py`: Zero-initialized mergeable `LoRALinear` & `LoRAConv2d`, `inject_lora`, `merge_lora_weights`, `unwrap_and_reset`, differentiable UniDepthV2 forward/decoder paths, and scale-invariant multi-scale log-gradient loss.
- `test_lora_v4.py` & `test_lora_sharp.py`: 4-point pre-flight identity/merge unit tests + Fold-0 6-way ablation (`L0`, `S0–S4`) proving the Kinect-blur trap and Synthetic-Edge Self-Distillation fix.
- `run_lora_v4_dual_cv.py`: 5-fold scene-grouped CV (249 unseen scenes) + 5-fold 27-category leave-room-type-out CV + Direct Fast Stage 2 equivalence verification + interleaved batch-1 RTX A6000 timing (`32.15 ms` merged / `33.72 ms` full).
- `run_final_locked_test_v4.py`: Full-795 refit, `final_lora_v4.pt` export, in-place merge, Phase A online SHA-256 lock (`test_gt_read_before_lock=false`), and Phase B bit-exact verified scoring.
- `infer_v4.py`: Standalone single-image metric depth + background-blur CLI with in-place LoRA merge.
- `build_v4_figures.py` & `build_extra_v4_figures.py`: Regenerate the 8 core visual result figures in `figures/` and 6 supplemental analysis/qualitative figures in `figures/extra/`.
- `visualize_v4_demos.py`: Renders side-by-side H.264 MP4 application demos (`v4_focus_sweep_nyu959.mp4` rack-focus bokeh sweep & `v4_pointcloud_3d_nyu463.mp4` 3D RGB-D point-cloud turntable).

## Representative Visual Results

| Official 654-Image NYU Metric | Raw UniDepthV2 | v1 (MLP) | v3 (`P4`+S2) | **Ours v4 (Merged LoRA + S2)** |
|---|---:|---:|---:|---:|
| **AbsRel ↓** | `0.114549` | `0.086806` | `0.086378` | **`0.079071`** |
| **RMSE (m) ↓** | `0.3989` | `0.3492` | `0.3465` | **`0.3260`** |
| **δ1 (%) ↑** | `89.225` | `93.575` | `93.600` | **`94.453`** |
| **Depth Pro BF1 ↑** | `0.3674` | `0.3683` | `0.4226` | **`0.4318`** |
| **BandAR ↓** | `0.16810` | `0.13845` | `0.13838` | **`0.13095`** |
| **3D FlyPix ↓** | `0.2601` | `0.2829` | `0.2526` | **`0.2441`** |
| **FlatTex ↓** | `0.00338` | `0.00369` | `0.00365` | **`0.00363`** (`-30.5%` vs. GF) |
| **Bokeh αMAE ↓** | `0.08541` | `0.06793` | `0.06767` | **`0.06083`** |
| **RTX A6000 Latency / FPS** | `33.18 ms` (30.1) | `33.79 ms` (29.6) | `40.52 ms` (24.7) | **`33.72 ms` (29.7 FPS)** |

Representative visual outputs are linked above (and under `figures/` and `figures/extra/`); full side-by-side rollercoaster videos, Middlebury outputs, per-image `nyu_results.csv`, and application renders are packaged in the Canvas results archive `depth_results.zip`.
