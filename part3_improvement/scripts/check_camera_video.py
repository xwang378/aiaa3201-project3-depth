"""Measure the frozen NYU camera scale's temporal behavior on the course clip."""

import json
import numpy as np
import cv2
import torch

from run_camera_features import OUT, digest, model, write
from video_flow_refine import SOURCE, PARAMS, FLOW_GATE_PX, PHOTO_GATE, warp


def main():
    frozen = json.loads((OUT / "frozen.json").read_text())
    decision = json.loads((OUT / "pretest_decision.json").read_text())
    assert decision["passes_accuracy_and_speed_gate"]
    camera = frozen["camera"]
    reader = cv2.VideoCapture(str(SOURCE))
    fps = float(reader.get(cv2.CAP_PROP_FPS))
    frames = []
    for _ in range(100):
        ok, frame = reader.read()
        if not ok:
            break
        height, width = frame.shape[:2]
        scale = min(1.0, 640 / max(height, width))
        frames.append(cv2.resize(frame, (round(width * scale), round(height * scale))))
    reader.release()
    assert len(frames) == 70
    height, width = frames[0].shape[:2]
    base = model()
    depths, scales, focals = [], [], []
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        for frame in frames:
            image = torch.from_numpy(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            predictions = base.infer(image.permute(2, 0, 1).cuda())
            intrinsics = predictions["intrinsics"].float().squeeze().cpu().numpy()
            depth = predictions["depth"].float().squeeze().cpu().numpy()
            assert (
                depth.shape == (height, width)
                and np.isfinite(depth).all()
                and (depth > 0).all()
            )
            fx, fy = float(intrinsics[0, 0]), float(intrinsics[1, 1])
            z = 0.5 * (np.log(fx / width) + np.log(fy / height))
            factor = np.exp(camera["b"] + camera["a"] * (z - camera["zmean"]))
            assert np.isfinite(factor) and factor > 0
            scales.append(factor)
            depths.append(depth)
            focals.append([fx, fy])
    raw = np.asarray(depths)
    scales = np.asarray(scales)
    corrected = raw * scales.astype(np.float32)[:, None, None]
    scalar = raw * scales.mean()
    ys, xs = np.mgrid[:height, :width].astype(np.float32)
    grid = np.stack([xs, ys], -1)
    gray = [cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) for frame in frames]
    coverage, temporal = [], {
        key: [] for key in ["raw", "fixed_matched_scale", "camera"]
    }
    for i in range(1, len(frames)):
        forward = cv2.calcOpticalFlowFarneback(gray[i - 1], gray[i], None, **PARAMS)
        backward = cv2.calcOpticalFlowFarneback(gray[i], gray[i - 1], None, **PARAMS)
        mapping = grid + backward
        inside = (
            (mapping[..., 0] >= 0)
            & (mapping[..., 0] <= width - 1)
            & (mapping[..., 1] >= 0)
            & (mapping[..., 1] <= height - 1)
        )
        cycle = np.linalg.norm(backward + warp(forward, mapping), axis=-1)
        photo = np.abs(
            frames[i].astype(np.float32)
            - warp(frames[i - 1].astype(np.float32), mapping)
        ).mean(-1)
        valid = inside & (cycle < FLOW_GATE_PX) & (photo < PHOTO_GATE)
        coverage.append(valid.mean())
        for key, depth in [
            ("raw", raw),
            ("fixed_matched_scale", scalar),
            ("camera", corrected),
        ]:
            current, aligned = (
                depth[i][valid],
                warp(depth[i - 1].astype("float32"), mapping)[valid],
            )
            temporal[key].append(
                float(np.abs(np.log(current) - np.log(aligned)).mean())
            )
    step = np.abs(np.diff(np.log(scales)))
    output = {
        "frames": len(frames),
        "fps": fps,
        "shape": [height, width],
        "frozen_sha256": digest(OUT / "frozen.json"),
        "clip_sha256": digest(SOURCE),
        "scale_range": [float(scales.min()), float(scales.max())],
        "adjacent_scale_change_median_percent": float(100 * np.expm1(np.median(step))),
        "adjacent_scale_change_p95_percent": float(
            100 * np.expm1(np.quantile(step, 0.95))
        ),
        "flow_mask_coverage": float(np.mean(coverage)),
        "mean_pairwise_log_depth_warp_error": {
            key: float(np.mean(v)) for key, v in temporal.items()
        },
        "per_frame_scale": scales.tolist(),
        "predicted_fx_fy": focals,
        "scope": "Single-clip transfer diagnostic for the frozen camera scale. Fixed Farneback RGB mask. Log-depth error is invariant to one clip-wide scale. No video ground truth or spatial head evaluation.",
    }
    write(OUT / "video_camera_diagnostic.json", output)
    print(
        "VIDEO CAMERA",
        json.dumps(
            {
                k: v
                for k, v in output.items()
                if k not in ["per_frame_scale", "predicted_fx_fy"]
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
