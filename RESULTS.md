# Monocular Metric Depth and Video Consistency

Xi WANG and Wenfei YANG

A frozen UniDepthV2 ViT-S backbone supplies camera and feature estimates in a single pass. On the 654 official NYU test images, our 5,507-parameter correction head reaches **0.086806 AbsRel**, a **24.22% reduction** from the matched baseline and **9.79%** from the previous flip ensemble.

## 5.1 Stereo geometry and frame-wise depth

For 15 quarter-resolution Middlebury Stereo v3 trainQ pairs, we divide fixed-point SGBM disparity by 16 and convert to metric depth using `Z = fB / (1000 × (d + doffs))`. A nonfinite or nonpositive disparity or a nonpositive denominator invalidates a prediction. MAE uses valid estimates on finite, positive ground-truth disparity. Coverage uses all finite, positive reference disparities as the denominator. Each scene receives equal weight.

| Split | Method | Disparity MAE ↓ | Coverage ↑ | CPU time |
|---|---|---:|---:|---:|
| All 15 pairs | Baseline SGBM | 1.9862 px | 75.285% | 40.3 ms/pair |
| All 15 pairs | First fixed-mask variant | 1.9531 px | 75.285% | 92.7 ms/pair |
| All 15 pairs | HH4 with fixed mask | 1.9199 px | 75.285% | 253.1 ms/pair |
| Five held-out pairs | Baseline SGBM | 2.2959 px | 73.435% | 32.5 ms/pair |
| Five held-out pairs | HH4 with fixed mask | 2.2534 px | 73.435% | 177.0 ms/pair |

Exposure variants stay together. Ten calibration pairs selected the HH4 variant. Its 3.33% lower MAE at matched coverage costs additional CPU time. The 15-pair result includes calibration scenes, and the five held-out scenes had been inspected in earlier experiments. WLS raised all-scene coverage to 84.22% while raising conditional MAE to 2.8544 px. Occlusions, reflections and weak texture remain difficult.

Depth Anything V2-Small and Video Depth Anything-Small use FP16, input-size parameter 518 and maximum edge 640. All 70 frames retain their original 24 fps and 360×640 outputs. Each method uses one display range throughout the clip. Flow-refined outputs inherit the corresponding baseline range.

## 5.2 Metric-depth reproduction and video

Independent Part 2 reproduction yielded AbsRel 0.114544, RMSE 0.398866 m and δ1 89.217%. Part 3 also reports a matched raw prediction from its own environment. The official RGB inference path uses a 490×644 encoder input and returns 480×640 metric depth.

The four-panel video compares RGB, frame-wise depth, VDA and VDA with half-resolution flow. Railings and occlusion boundaries fluctuate during fast motion. Offline fusion uses forward/backward consistency, photometric agreement, depth disagreement and edge thresholds. Both flow resolutions use the same full-resolution evaluation mask, with 92.61% coverage.

| Cached base model | Original temporal proxy ↓ | Full-resolution flow ↓ | Half-resolution flow ↓ | Half-resolution postprocessing |
|---|---:|---:|---:|---:|
| Frame-wise DA V2 | 0.008499 | 0.007117 | 0.007159 | 89.42 ms/frame |
| VDA | 0.006886 | 0.006398 | 0.006421 | 99.38 ms/frame |

In the separate teammate A6000 run, frame-wise DA took 276.77 ms/frame and 388.83 MiB. VDA took 181.91 ms/frame and 8015.98 MiB. CPU postprocessing was timed independently. The warp proxy measures temporal consistency on this RGB-only clip. The archive includes the RAFT-Small comparison.

## 5.3 Camera calibration and spatial correction

One RGB pass yields raw depth, predicted focal lengths and features. The focal lengths set an image-specific multiplier. The spatial head uses a 35×46 grid with 256 decoder channels, 64 depth-branch channels, log depth and log confidence. A global branch and a mean-centered local branch predict a bounded log residual. We bilinearly upsample it and multiply the camera-calibrated depth by its exponential.

The 795 development images form five scene-grouped folds over 249 scenes. Each fold fits on 636 images and holds out 159. AbsRel governs selection. Sampling applies only to fitting. Evaluation uses every valid pixel. A global-scale linear-head ablation separates the benefit of reusing features from camera scaling.

| Out-of-fold method | AbsRel ↓ | RMSE ↓ | δ₁ ↑ |
|---|---:|---:|---:|
| Raw UniDepthV2 | 0.117943 | 0.430358 m | 88.422% |
| Global scale | 0.104132 | 0.417677 m | 89.815% |
| Previous flip ensemble | 0.100443 | 0.403963 m | 90.585% |
| Per-image camera scale | 0.098681 | 0.405796 m | 91.930% |
| Global scale + linear head | 0.090753 | 0.383240 m | 92.881% |
| Camera scale + linear head | 0.090624 | 0.384213 m | 92.834% |
| **Camera scale + nonlinear head** | **0.090326** | **0.384385 m** | **92.941%** |

Feature reuse accounts for most of the gain. With a linear head, camera scale improves AbsRel slightly while RMSE and δ1 favor global scale. The selected nonlinear head beats global scale plus a linear head in three of five folds, and the descriptive scene-resampling interval crosses zero.

We refit on all 795 development images and freeze all parameters. All 654 test predictions were generated and locked before reading test depths. Each method uses crop `[45:471,41:601]`, finite ground truth strictly between 0.001 and 10 m, predictions clipped to that range and equally weighted image scores. The old ensemble cache was rescored with the same function. Earlier test results were known, and selection for this version used development scores.

| Method on 654 test images | AbsRel ↓ | RMSE ↓ | δ₁ ↑ |
|---|---:|---:|---:|
| Matched raw UniDepthV2 | 0.114549 | 0.398856 m | 89.225% |
| Global scale | 0.101464 | 0.393835 m | 89.760% |
| Previous flip ensemble | 0.096224 | 0.373654 m | 91.311% |
| Per-image camera scale | 0.094356 | 0.371190 m | 92.487% |
| **Camera scale + nonlinear head** | **0.086806** | **0.349182 m** | **93.575%** |

Against the old ensemble, RMSE fell by 6.55% and δ1 rose by 2.264 percentage points. Per-image AbsRel improved on 358 images and worsened on 296. In bedroom 1094 the rear wall and bed region worsened. Cases 85 and 1193 show other regressions using the same error scale.

| Matched full-model compute | Median latency | P95 | Peak GPU memory |
|---|---:|---:|---:|
| Raw model | 23.42 ms | 23.81 ms | 485.84 MiB |
| Previous flip ensemble | 64.95 ms | 65.86 ms | 787.06 MiB |
| **Primary method** | **23.72 ms** | **23.98 ms** | **498.44 MiB** |

Each configuration ran twice on 12 fixed development images after three warmups on an RTX A6000. Timing covers official preprocessing and postprocessing, backbone, feature extraction, interpolation and correction. It excludes loading, disk I/O, transfers and scoring. The backbone uses FP16 autocast and the head uses FP32. Median latency fell by 63.49% relative to the ensemble.

A separate transfer diagnostic used only the camera branch on the 70 video frames. Adjacent scale changes had a median of 0.420% and P95 of 1.812%. The fixed-mask mean log-depth warp residual moved from 0.056686 to 0.054462. VDA and the flow variants supply the main video demonstration.

## Depth-aware background blur

Every method uses a 2 m focus distance, 1 m transition and Gaussian sigma of 12 px. A background-normalized convolution renders each depth estimate. The course mask and a synthetic ground-truth-depth render define the comparison.

| Depth source | Alpha MAE on 654 images ↓ | RGB MAE on 654 images ↓ | NYU 959 Alpha MAE ↓ |
|---|---:|---:|---:|
| Raw UniDepthV2 | 0.085406 | 0.005906 | 0.035080 |
| Previous flip ensemble | 0.075346 | 0.005246 | 0.047916 |
| **Primary method** | **0.067928** | **0.004764** | 0.052574 |

Mean blend-weight and pixel error improve across the 654 images. On the fixed illustration, NYU 959, alpha MAE rises. The archive includes these same-setting stills and the earlier ensemble focus-sweep video. Pixel and blend-weight errors measure agreement with the synthetic reference.

## Release

The CVPR report links to the public repository at the end of its abstract. The demo archive includes all 70 video frames, 15 stereo scenes, qualitative and floating-point NYU examples, application outputs and per-image scores. Complete NYU prediction caches remain on the course server. [Project repository](https://github.com/xwang378/aiaa3201-project3-depth)
