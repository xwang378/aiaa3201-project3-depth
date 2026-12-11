# AIAA 3201 Project 3 — Final Verified Results (V4)

**Authors:** Xi WANG, Wenfei YANG  
**Repository:** https://github.com/xwang378/aiaa3201-project3-depth  
**Locked Official Test SHA-256 (654 images, `test_gt_read_before_lock=false`):** `770e224da3ba07d00db30051b08c03b9d60a13b04b48bf7ded39af7c22035905`  
**LoRA Adapter Checkpoint SHA-256 (`final_lora_v4.pt`, 465,928 params = 1.36%, 3.83 MB):** `7c8a1d7814d5ba6b60f26301e6137acba1ca76d8d2869dac2e9c5424ca982ac8`

## 1. Official 654-Image NYU Depth V2 Test Results (Crop `[45:471, 41:601]`, Zero Test Alignment)

UniDepthV2 ViT-S preserves official preprocessing (`480×640` RGB resized to `490×644` encoder grid, FP16 autocast) and outputs `480×640` metric depth evaluated on `[45:471, 41:601]` where `0.001 < d_GT < 10 m`.

| Method | AbsRel ↓ | RMSE (m) ↓ | δ1 (%) ↑ | BF1 ↑ | BandAR ↓ | FlyPix ↓ | FlatTex ↓ | Bokeh αMAE ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Raw UniDepthV2 ViT-S | 0.114549 | 0.3989 | 89.225 | 0.3674 | 0.16810 | 0.2601 | 0.00338 | 0.08541 |
| Constant Scale (strict 5.3B) | 0.101464 | 0.3938 | 89.760 | 0.3674 | 0.15216 | 0.2637 | 0.00339 | 0.07962 |
| Previous Flip Ensemble | 0.096224 | 0.3737 | 91.311 | 0.3288 | 0.14804 | 0.2696 | 0.00392 | 0.07535 |
| Camera Scale Only `s(z)` | 0.094356 | 0.3712 | 92.487 | 0.3674 | 0.14701 | 0.2666 | 0.00338 | 0.07361 |
| Camera + Features v1 (bilinear) | 0.086806 | 0.3492 | 93.575 | 0.3683 | 0.13845 | 0.2829 | 0.00369 | 0.06793 |
| Ours v3 (Stage 1 `P4` + Fast Stage 2) | 0.086378 | 0.3465 | 93.600 | 0.4226 | 0.13838 | 0.2526 | 0.00365 | 0.06767 |
| v4 Merged Geo-LoRA Only | 0.079013 | 0.3255 | 94.458 | 0.3815 | 0.13062 | 0.2634 | 0.00353 | 0.06082 |
| v4 + Naive RGB Guided Filter | 0.079315 | 0.3247 | 94.417 | 0.3160 | 0.13102 | 0.3339 | 0.00522 | 0.06121 |
| v4 + Ungated Snapping | 0.079080 | 0.3261 | 94.453 | 0.4461 | 0.13098 | 0.2389 | 0.00402 | 0.06084 |
| **Ours v4 (Merged Geo-LoRA + Direct Fast S2)** | **0.079071** | **0.3260** | **94.453** | **0.4318** | **0.13095** | **0.2441** | **0.00363** | **0.06083** |

### Key Verified Breakthroughs (Ours v4)
- **Sub-0.080 Metric Accuracy**: AbsRel `0.079071` (`-30.97%` vs. raw, `-17.83%` vs. flip ensemble, `-0.00773` vs. v1, `-0.00731` vs. v3); RMSE `0.3260 m` (`-72.9 mm` vs. raw, `-23.2 mm` vs. v1, `-20.5 mm` vs. v3); δ1 `94.453%`; severe regressions (`>0.05` AbsRel worse than raw) cut `-42.5%` (`40 -> 23`).
- **Emergent Camera Self-Calibration (Zero Intrinsics GT)**: Predicted `fx` std collapses `15.7x` from raw mean `546.6 ± 91.0 px` (median `572.6 px`) directly onto **`518.4 ± 5.8 px` (median `518.1 px`)**, matching true Kinect `518.86 px` within `0.15%`.
- **Boundary Sharpness & Anti-Texture-Copy**: Pre-Stage-2 BF1 rises to `0.3815` (via frozen high-res convs + scale-invariant Synthetic-Edge Self-Distillation); Direct Fast Stage 2 lifts BF1 to **`0.4318`** (`+17.24%` vs. v1, exact 0-px BF1 `0.2636`), cuts 3D FlyPix to **`0.2441`** (`-13.72%` vs. v1, cleaner than raw `0.2601`), cuts Bokeh Alpha MAE to **`0.06083`** (`-10.45%` vs. v1), and keeps FlatTex at **`0.00363`** (`-30.52%` vs. naive RGB GF on **652/654** images).
- **Real-Time 29.7 FPS Throughput (RTX A6000, `490×644` encoder input, FP16, 36 Interleaved Samples)**: Merging all 60 LoRA layers in-place yields `0.0 ms` / `0 MiB` algorithmic overhead (`32.15 ms`, `9.54e-7 m` FP32 equivalence), and Direct Fast Stage 2 adds just **`+1.57 ms`** (`18.5x` speedup vs. legacy `29.05 ms` loop, underflow-guarded at `1e-20`) -> **`33.72 ms` (29.7 FPS)** at `544.1 MiB` peak VRAM (`6.80 ms` faster than v3).

## 2. Development 10-Fold Dual-CV (795 Official `trainNdxs`, Zero Test Access)
- **Scene-Grouped 5-Fold CV (249 unseen scenes, 5/5 folds won vs. v3)**: AbsRel `0.084981` (vs. `0.08971` v3, `0.09045` v1), RMSE `0.3639 m` (`-16.2 mm` vs. v3), δ1 `93.497%`, BF1 `0.4256`, FlyPix `0.2450`, severe regressions `50 -> 39 -> 31`.
- **27-Category Leave-Room-Type-Out 5-Fold CV (zero category overlap, 5/5 folds won vs. v3)**: AbsRel `0.087347` (vs. `0.09159` v3, `0.09308` v1), RMSE `0.3682 m` (`-16.5 mm` vs. v3), δ1 `93.343%`.

## 3. Middlebury Stereo & Rollercoaster Video Baselines
- **Middlebury trainQ (15 pairs)**: SGBM `1.9862 px` -> HH4 fixed-mask `1.9199 px` (`-3.33%`) @ `75.285%` coverage; held-out 5 pairs `2.2959 -> 2.2534 px`.
- **Rollercoaster Video (70 frames, 24 fps, `360×640`, FP16, input `518`)**: Half-res Farneback flow fusion reduces fixed-mask VDA warp discrepancy by `-6.76%` (`0.006886 -> 0.006421`; DA V2 `-15.76%`, `0.008499 -> 0.007159`).
