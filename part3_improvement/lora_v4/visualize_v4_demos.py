"""Generate V4 dynamic application demo videos (depth-aware rack-focus bokeh & 3D RGB-D point-cloud turntable).

Uses the locked representative visual bundle (`visual_bundle_v4.npz`, produced by `run_final_locked_test_v4.py`)
to render two H.264 MP4 side-by-side demos comparing v1 (bilinear MLP) against Ours v4 (Merged Geo-LoRA + Direct S2):
  1. `v4_focus_sweep_nyu959.mp4` (1280x720, 24 fps, 5.0 s): continuous depth-aware rack-focus sweep (1.2 m -> 4.2 m)
     with synchronized 4x zoomed lampshade-rim crops and live focus-plane indicator.
  2. `v4_pointcloud_3d_nyu463.mp4` (1280x640, 24 fps, 4.0 s): pure-NumPy Z-buffered 3D RGB-D point-cloud orbit
     (-28 deg -> +28 deg) illustrating 57% fewer mid-air flying pixels and sharper object boundaries.

Usage (from repository root):
    python part3_improvement/lora_v4/visualize_v4_demos.py \\
        --bundle part3_improvement/lora_v4/visual_bundle_v4.npz \\
        --out part3_improvement/results/lora_v4/demos
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np

FX_NYU, FY_NYU, CX_NYU, CY_NYU = 518.8579, 519.4696, 325.5824, 253.7362


def _open_mp4_writer(out_path: Path, fps: float, width: int, height: int):
    import cv2

    out_path.parent.mkdir(parents=True, exist_ok=True)
    for fourcc_str in ("avc1", "H264", "mp4v"):
        writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*fourcc_str), fps, (width, height))
        if writer.isOpened():
            return writer, fourcc_str
    raise RuntimeError(f"Failed to open OpenCV VideoWriter for {out_path}")


def render_rack_focus_bokeh(rgb_f32: np.ndarray, depth_m: np.ndarray, focus_m: float,
                            ramp_m: float = 0.70, sigma_px: float = 12.0) -> np.ndarray:
    """Normalized out-of-focus Gaussian bokeh centered on focal plane `focus_m`."""
    import cv2

    # Smooth circle-of-confusion weight: 0 at focal plane, ramping smoothly to 1 away from focus
    dist = np.abs(depth_m.astype(np.float32) - float(focus_m))
    alpha = np.clip((dist - 0.15) / max(ramp_m, 1e-4), 0.0, 1.0)
    num = cv2.GaussianBlur(rgb_f32 * alpha[..., None], (0, 0), sigma_px, borderType=cv2.BORDER_REFLECT)
    den = cv2.GaussianBlur(alpha, (0, 0), sigma_px, borderType=cv2.BORDER_REFLECT)
    blur = num / np.maximum(den[..., None], 1e-6)
    out = (1.0 - alpha[..., None]) * rgb_f32 + alpha[..., None] * blur
    return np.clip(np.round(out * 255.0), 0, 255).astype(np.uint8)


def build_focus_sweep_demo(bundle: dict, out_path: Path, preview_path: Path | None = None,
                           n_frames: int = 120, fps: float = 24.0) -> dict:
    import cv2

    ids = bundle["nyu_index_0based"].tolist()
    i959 = ids.index(959)
    rgb_u8 = bundle["rgb"][i959]
    rgb_f32 = rgb_u8.astype(np.float32) / 255.0
    d_v1 = np.clip(bundle.get("v1_bilinear", bundle["raw"])[i959].astype(np.float32), 0.001, 10.0)
    d_v4 = np.clip(bundle["v4_final_full"][i959].astype(np.float32), 0.001, 10.0)
    d_gt = np.clip(bundle["gt"][i959].astype(np.float32), 0.001, 10.0)

    # Same lampshade rim crop as Figure 6 in the paper
    y0, y1, x0, x1 = 186, 258, 418, 514
    W, H = 1280, 720
    writer, codec = _open_mp4_writer(out_path, fps, W, H)

    f_min, f_max = 1.2, 4.2
    col_xs = [20, 440, 860]
    pw, ph = 400, 300
    cw, ch = 400, 270
    top_y = 66
    crop_y = 398

    # Map crop box from 640x480 onto 400x300 panel
    sx, sy = pw / 640.0, ph / 480.0
    bx0, by0 = int(round(x0 * sx)), int(round(y0 * sy))
    bx1, by1 = int(round(x1 * sx)), int(round(y1 * sy))

    titles = [
        ("v1 Baseline (5.5K MLP, bilinear)", (215, 225, 235), (90, 105, 120)),
        ("Ours v4 (Merged Geo-LoRA + Direct S2)", (130, 245, 185), (40, 190, 120)),
        ("GT Depth Reference", (220, 230, 240), (110, 130, 150)),
    ]

    for fi in range(n_frames):
        # Smooth periodic cosine sweep: 1.2 -> 4.2 -> 1.2 m
        phase = 0.5 * (1.0 - np.cos(2.0 * np.pi * fi / n_frames))
        focus_m = f_min + (f_max - f_min) * phase

        r_v1 = render_rack_focus_bokeh(rgb_f32, d_v1, focus_m)
        r_v4 = render_rack_focus_bokeh(rgb_f32, d_v4, focus_m)
        r_gt = render_rack_focus_bokeh(rgb_f32, d_gt, focus_m)

        canvas = np.full((H, W, 3), (20, 26, 34), dtype=np.uint8)  # dark slate BGR

        # Top banner
        cv2.rectangle(canvas, (0, 0), (W, 48), (14, 19, 26), -1)
        cv2.putText(canvas, "AIAA 3201 Project 3 (V4)  |  Depth-Aware Rack-Focus Bokeh Sweep (NYU 959)",
                    (20, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.66, (238, 244, 250), 1, cv2.LINE_AA)
        cv2.putText(canvas, f"Focus Plane: {focus_m:.2f} m   (sigma = 12 px)",
                    (920, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (130, 245, 185), 2, cv2.LINE_AA)

        for idx_c, (img_rgb, (label, txt_col, bdr_col)) in enumerate(zip((r_v1, r_v4, r_gt), titles)):
            cx = col_xs[idx_c]
            img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
            full_s = cv2.resize(img_bgr, (pw, ph), interpolation=cv2.INTER_AREA)
            crop_s = cv2.resize(img_bgr[y0:y1, x0:x1], (cw, ch), interpolation=cv2.INTER_CUBIC)

            # Draw yellow ROI box on full view
            cv2.rectangle(full_s, (bx0, by0), (bx1, by1), (80, 230, 255), 2)

            canvas[top_y:top_y + ph, cx:cx + pw] = full_s
            canvas[crop_y:crop_y + ch, cx:cx + cw] = crop_s

            thick = 3 if idx_c == 1 else 1
            cv2.rectangle(canvas, (cx - 1, top_y - 1), (cx + pw, top_y + ph), bdr_col, thick)
            cv2.rectangle(canvas, (cx - 1, crop_y - 1), (cx + cw, crop_y + ch), bdr_col, thick)

            cv2.putText(canvas, label, (cx + 4, top_y - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.52, txt_col, 1, cv2.LINE_AA)
            cv2.putText(canvas, "4x Lampshade Rim Zoom", (cx + 4, crop_y - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.46, (175, 195, 210), 1, cv2.LINE_AA)

        # Footer focus slider bar + quantitative metrics
        bar_x0, bar_x1, bar_y = 140, 620, 695
        cv2.putText(canvas, f"Focus {f_min:.1f}m", (42, 700), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (185, 200, 215), 1, cv2.LINE_AA)
        cv2.putText(canvas, f"{f_max:.1f}m", (632, 700), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (185, 200, 215), 1, cv2.LINE_AA)
        cv2.line(canvas, (bar_x0, bar_y), (bar_x1, bar_y), (75, 92, 108), 5, cv2.LINE_AA)
        knob_x = int(round(bar_x0 + (bar_x1 - bar_x0) * phase))
        cv2.line(canvas, (bar_x0, bar_y), (knob_x, bar_y), (65, 210, 140), 5, cv2.LINE_AA)
        cv2.circle(canvas, (knob_x, bar_y), 8, (130, 245, 185), -1, cv2.LINE_AA)

        cv2.putText(canvas, "654-img Test: Bokeh aMAE 0.0679 -> 0.0608 (-10.5%) | NYU 959 BF1 0.418 -> 0.449 | FlyPix 0.228 -> 0.184",
                    (705, 700), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (195, 210, 224), 1, cv2.LINE_AA)

        writer.write(canvas)
        if preview_path is not None and fi == 22:  # ~2.0 m focus plane
            preview_path.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(preview_path), canvas)

    writer.release()
    return {
        "file": str(out_path),
        "codec": codec,
        "frames": n_frames,
        "fps": fps,
        "resolution": [W, H],
        "size_mb": round(out_path.stat().st_size / (1 << 20), 2),
    }


def _unproject_nyu(depth_m: np.ndarray, rgb_u8: np.ndarray, stride: int = 2) -> tuple[np.ndarray, np.ndarray]:
    """Unproject valid NYU crop [45:471, 41:601] into 3D points (N, 3) and BGR colors (N, 3)."""
    ys = np.arange(45, 471, stride, dtype=np.float32)
    xs = np.arange(41, 601, stride, dtype=np.float32)
    gx, gy = np.meshgrid(xs, ys)
    z = np.clip(depth_m[45:471:stride, 41:601:stride].astype(np.float32), 0.1, 10.0)
    rgb = rgb_u8[45:471:stride, 41:601:stride]
    valid = np.isfinite(z) & (z > 0.2) & (z < 6.0)
    zv = z[valid]
    xv = (gx[valid] - CX_NYU) * zv / FX_NYU
    yv = (gy[valid] - CY_NYU) * zv / FY_NYU
    pts = np.stack([xv, yv, zv], axis=1)
    bgr = rgb[valid][:, ::-1].copy()
    return pts, bgr


def _render_pointcloud_view(pts: np.ndarray, bgr: np.ndarray, center: np.ndarray,
                            azim_deg: float, elev_deg: float,
                            out_w: int = 610, out_h: int = 510,
                            f_cam: float = 520.0, cam_dist: float = 3.25) -> np.ndarray:
    """Fast pure-NumPy Z-buffered 3D RGB-D point-cloud splat renderer (2x2 splats)."""
    th = np.deg2rad(azim_deg)
    el = np.deg2rad(elev_deg)

    # Rotate points around scene center (Y-down camera coordinates)
    rel = pts - center[None, :]
    ct, st = np.cos(th), np.sin(th)
    ce, se = np.cos(el), np.sin(el)

    # Yaw around Y axis
    x1 = ct * rel[:, 0] + st * rel[:, 2]
    y1 = rel[:, 1]
    z1 = -st * rel[:, 0] + ct * rel[:, 2]

    # Pitch around X axis (positive elev looks slightly down onto scene)
    x2 = x1
    y2 = ce * y1 + se * z1
    z2 = -se * y1 + ce * z1 + cam_dist

    in_front = z2 > 0.25
    x2, y2, z2, c = x2[in_front], y2[in_front], z2[in_front], bgr[in_front]

    u = np.round(f_cam * (x2 / z2) + out_w * 0.5).astype(np.int32)
    v = np.round(f_cam * (y2 / z2) + out_h * 0.5).astype(np.int32)
    keep = (u >= 0) & (u < out_w - 1) & (v >= 0) & (v < out_h - 1)
    u, v, z2, c = u[keep], v[keep], z2[keep], c[keep]

    # Painter's algorithm back-to-front (farther Z drawn first -> nearest overwrites cleanly!)
    order = np.argsort(-z2)
    u, v, c = u[order], v[order], c[order]

    img = np.full((out_h, out_w, 3), (18, 22, 29), dtype=np.uint8)
    # 2x2 splat for dense, visually solid surfaces while keeping mid-air flying pixels clearly visible
    img[v, u] = c
    img[v, u + 1] = c
    img[v + 1, u] = c
    img[v + 1, u + 1] = c
    return img


def build_pointcloud_turntable_demo(bundle: dict, out_path: Path, preview_path: Path | None = None,
                                    n_frames: int = 96, fps: float = 24.0) -> dict:
    import cv2

    ids = bundle["nyu_index_0based"].tolist()
    i463 = ids.index(463)
    rgb_u8 = bundle["rgb"][i463]
    d_v1 = bundle.get("v1_bilinear", bundle["raw"])[i463]
    d_v4 = bundle["v4_final_full"][i463]
    d_gt = bundle["gt"][i463]

    pts_v1, bgr_v1 = _unproject_nyu(d_v1, rgb_u8, stride=1)
    pts_v4, bgr_v4 = _unproject_nyu(d_v4, rgb_u8, stride=1)
    pts_gt, _ = _unproject_nyu(d_gt, rgb_u8, stride=2)
    center = np.median(pts_gt, axis=0).astype(np.float32)

    W, H = 1280, 640
    pw, ph = 610, 510
    writer, codec = _open_mp4_writer(out_path, fps, W, H)

    thumb_bgr = cv2.resize(cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2BGR), (144, 108), interpolation=cv2.INTER_AREA)

    for fi in range(n_frames):
        ang_rad = 2.0 * np.pi * fi / n_frames
        azim = 28.0 * np.sin(ang_rad)
        elev = 11.0 + 5.0 * np.cos(ang_rad)

        img_v1 = _render_pointcloud_view(pts_v1, bgr_v1, center, azim, elev, out_w=pw, out_h=ph)
        img_v4 = _render_pointcloud_view(pts_v4, bgr_v4, center, azim, elev, out_w=pw, out_h=ph)

        canvas = np.full((H, W, 3), (20, 26, 34), dtype=np.uint8)
        cv2.rectangle(canvas, (0, 0), (W, 48), (14, 19, 26), -1)
        cv2.putText(canvas, "AIAA 3201 Project 3 (V4)  |  3D RGB-D Point-Cloud Turntable (NYU 463)",
                    (20, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.66, (238, 244, 250), 1, cv2.LINE_AA)
        cv2.putText(canvas, f"Orbit Azimuth: {azim:+5.1f} deg   Elev: {elev:4.1f} deg",
                    (900, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (130, 245, 185), 2, cv2.LINE_AA)

        top_y = 74
        canvas[top_y:top_y + ph, 20:20 + pw] = img_v1
        canvas[top_y:top_y + ph, 650:650 + pw] = img_v4

        cv2.rectangle(canvas, (19, top_y - 1), (20 + pw, top_y + ph), (105, 90, 170), 2)
        cv2.rectangle(canvas, (649, top_y - 1), (650 + pw, top_y + ph), (55, 200, 125), 3)

        cv2.putText(canvas, "v1 (bilinear MLP)  |  FlyPix 16.3%  |  BF1 0.196  |  AbsRel 0.0755",
                    (24, top_y - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (160, 175, 245), 1, cv2.LINE_AA)
        cv2.putText(canvas, "Ours v4 (Merged LoRA + S2)  |  FlyPix 6.9% (-57%)  |  BF1 0.259  |  AbsRel 0.0679",
                    (654, top_y - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.51, (130, 245, 185), 1, cv2.LINE_AA)

        # Inset RGB thumbnail in bottom-center overlap-free corner of left panel
        tx, ty = 32, top_y + ph - 120
        canvas[ty:ty + 108, tx:tx + 144] = thumb_bgr
        cv2.rectangle(canvas, (tx - 1, ty - 1), (tx + 144, ty + 108), (220, 230, 240), 1)
        cv2.putText(canvas, "Input RGB", (tx + 4, ty - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (220, 230, 240), 1, cv2.LINE_AA)

        cv2.putText(canvas, "Unprojected with Kinect intrinsics (fx=518.9, fy=519.5 px). Notice dense mid-air flying-pixel curtains in v1 vs. clean object silhouettes in Ours v4.",
                    (24, H - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (195, 210, 224), 1, cv2.LINE_AA)

        writer.write(canvas)
        if preview_path is not None and fi == 24:  # +28 deg orbit angle (maximum parallax!)
            preview_path.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(preview_path), canvas)

    writer.release()
    return {
        "file": str(out_path),
        "codec": codec,
        "frames": n_frames,
        "fps": fps,
        "resolution": [W, H],
        "size_mb": round(out_path.stat().st_size / (1 << 20), 2),
    }


def main() -> None:
    import os
    here = Path(__file__).resolve().parent
    default_candidates = [
        here.parent / "results/lora_v4/final_test/visual_bundle_v4.npz",
        here / "visual_bundle_v4.npz",
    ]
    if os.environ.get("PROJECT3_OUT_DIR"):
        default_candidates.insert(0, Path(os.environ["PROJECT3_OUT_DIR"]) / "visual_bundle_v4.npz")
    default_bundle = next((p for p in default_candidates if p.exists()), default_candidates[0])
    parser = argparse.ArgumentParser(description="Render V4 dynamic bokeh focus-sweep and 3D point-cloud demo MP4s.")
    parser.add_argument("--bundle", type=Path, default=default_bundle,
                        help="Path to visual_bundle_v4.npz (generated by run_final_locked_test_v4.py).")
    parser.add_argument("--out", type=Path, default=here / "demos", help="Output directory for MP4 videos.")
    parser.add_argument("--preview-dir", type=Path, default=None, help="Optional directory to save keyframe preview PNGs.")
    args = parser.parse_args()

    if not args.bundle.exists():
        print(f"[INFO] Visual bundle not found at {args.bundle}. "
              "Run run_final_locked_test_v4.py on the NYU dataset first to generate visual_bundle_v4.npz.")
        return

    t0 = time.time()
    bundle = dict(np.load(args.bundle))
    prev_focus = (args.preview_dir / "preview_focus_sweep.png") if args.preview_dir else None
    prev_pc = (args.preview_dir / "preview_pointcloud_3d.png") if args.preview_dir else None

    info_focus = build_focus_sweep_demo(bundle, args.out / "v4_focus_sweep_nyu959.mp4", preview_path=prev_focus)
    info_pc = build_pointcloud_turntable_demo(bundle, args.out / "v4_pointcloud_3d_nyu463.mp4", preview_path=prev_pc)

    meta = {"elapsed_sec": round(time.time() - t0, 2), "focus_sweep": info_focus, "pointcloud_3d": info_pc}
    (args.out / "demos_metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
