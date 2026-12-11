"""Single-image metric depth + depth-aware background blur inference with V4 Merged Geometric LoRA + Direct Fast Stage 2.

Usage (from repository root):
    python part3_improvement/lora_v4/infer_v4.py \\
        --image path/to/input.png \\
        --out output_dir \\
        --weights /path/to/unidepth_v2_vits14 \\
        --lora part3_improvement/lora_v4/final_lora_v4.pt
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path.cwd()
HERE = Path(__file__).resolve().parent
P3_ROOT = HERE.parent
for p in (
    ROOT / "third_party/UniDepth",
    HERE,
    P3_ROOT / "edge_aware_v2",
    P3_ROOT / "stage1_upgrade_v3",
    ROOT / "edge_aware_v2",
    ROOT / "stage1_upgrade_v3",
):
    if p.exists() and str(p) not in sys.path:
        sys.path.insert(0, str(p))


def apply_stage2_direct(depth_b1hw, rgb_b3hw_f32, params: dict):
    import torch
    import fast_edge_refinement as fast

    log_d0 = depth_b1hw.float().clamp_min(1e-6).log()
    out_log, gate = fast.anchor_color_guided_snapping_fast(
        log_d0,
        rgb_b3hw_f32,
        radius=int(params.get("snap_r", 5)),
        sigma_c=float(params.get("sigma_c", 0.08)),
        sigma_s=float(params.get("sigma_s", 5.0)),
        sigma_g=float(params.get("sigma_g", 0.05)),
        sigma_d=float(params.get("sigma_d", 0.0)),
        mode=str(params.get("mode", "weighted_median")),
        strength=float(params.get("strength", 0.70)),
        use_gate=True,
        gate_r=int(params.get("gate_r", 3)),
        tau_lo=float(params.get("tau_lo", 0.12)),
        tau_hi=float(params.get("tau_hi", 0.26)),
        slope_lo=float(params.get("slope_lo", 0.03)),
        slope_hi=float(params.get("slope_hi", 0.07)),
        rgb_lo=float(params.get("rgb_lo", 0.04)),
        rgb_hi=float(params.get("rgb_hi", 0.12)),
        max_shift=float(params.get("max_shift", 0.25)),
        iters=int(params.get("iters", 1)),
        underflow_thresh=1e-20,
    )
    return torch.exp(out_log), gate


def render_background_blur(rgb_u8: np.ndarray, depth_m: np.ndarray, focus_m: float = 2.0, ramp_m: float = 1.0, sigma_px: float = 12.0) -> np.ndarray:
    import cv2
    img = rgb_u8.astype(np.float32) / 255.0
    alpha = np.clip((depth_m.astype(np.float32) - focus_m) / max(ramp_m, 1e-4), 0.0, 1.0)
    num = cv2.GaussianBlur(img * alpha[..., None], (0, 0), sigma_px, borderType=cv2.BORDER_REFLECT)
    den = cv2.GaussianBlur(alpha, (0, 0), sigma_px, borderType=cv2.BORDER_REFLECT)
    bg = num / np.maximum(den[..., None], 1e-6)
    out = (1.0 - alpha[..., None]) * img + alpha[..., None] * bg
    return np.clip(np.round(out * 255.0), 0, 255).astype(np.uint8)


def colorize_depth(depth_m: np.ndarray, vmin: float = 0.5, vmax: float = 6.0) -> np.ndarray:
    import cv2
    norm = np.clip((depth_m - vmin) / max(vmax - vmin, 1e-4), 0.0, 1.0)
    u8 = np.round((1.0 - norm) * 255.0).astype(np.uint8)
    bgr = cv2.applyColorMap(u8, cv2.COLORMAP_TURBO)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def main() -> None:
    parser = argparse.ArgumentParser(description="V4 Merged Geometric LoRA + Direct Fast Stage 2 inference.")
    parser.add_argument("--image", required=True, type=Path, help="Input RGB image path.")
    parser.add_argument("--out", required=True, type=Path, help="Output directory.")
    parser.add_argument(
        "--weights",
        type=Path,
        default=Path(os.environ.get("PROJECT3_WEIGHTS_DIR", "/data/disk1/shared/aiaa3201/checkpoints/unidepth_v2_vits14")),
        help="Local pretrained UniDepthV2 ViT-S directory (or HuggingFace ID).",
    )
    parser.add_argument(
        "--lora",
        type=Path,
        default=HERE / "final_lora_v4.pt",
        help="Path to V4 LoRA checkpoint (final_lora_v4.pt).",
    )
    parser.add_argument("--focus-m", type=float, default=2.0, help="Focus plane in meters for background blur.")
    parser.add_argument("--ramp-m", type=float, default=1.0, help="Transition ramp width in meters.")
    parser.add_argument("--sigma-px", type=float, default=12.0, help="Gaussian blur sigma in pixels.")
    parser.add_argument("--skip-stage2", action="store_true", help="Skip Direct Fast Stage 2 edge snapping.")
    args = parser.parse_args()

    import cv2
    import torch
    import lora_unidepth as lu
    from unidepth.models import UniDepthV2

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.lora, map_location="cpu", weights_only=False)
    cfg = ckpt["cfg"]
    s2_params = ckpt["stage2_params"]

    local_only = args.weights.exists()
    model = UniDepthV2.from_pretrained(str(args.weights), local_files_only=local_only).to(device).eval()
    lu.inject_lora(
        model,
        rank=cfg["rank"],
        alpha=cfg["alpha"],
        dropout=0.0,
        encoder_last_k=cfg["encoder_last_k"],
        adapt_camera_layer=cfg["adapt_camera_layer"],
        adapt_conv=cfg["adapt_conv"],
    )
    lu.load_lora_state_dict(model, ckpt["lora_state_dict"])
    n_merged = lu.merge_lora_weights(model)
    model.eval()

    bgr = cv2.imread(str(args.image), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Could not read image: {args.image}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    x_u8 = torch.from_numpy(rgb).permute(2, 0, 1).to(device)

    t0 = time.perf_counter()
    with torch.inference_mode():
        if device.type == "cuda":
            with torch.autocast("cuda", dtype=torch.float16):
                res = model.infer(x_u8)
        else:
            res = model.infer(x_u8)
        d_m = res["depth"].float()
        K_pred = res["intrinsics"].float().squeeze(0).cpu().numpy()
        if args.skip_stage2:
            d_fin = d_m
            gate_frac = 0.0
        else:
            rgb_f32 = x_u8.float()[None] / 255.0
            d_fin, gate_t = apply_stage2_direct(d_m, rgb_f32, s2_params)
            gate_frac = float((gate_t > 1e-4).float().mean().item())
        if device.type == "cuda":
            torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    depth_np = d_fin.squeeze().cpu().numpy().astype(np.float32)
    args.out.mkdir(parents=True, exist_ok=True)
    np.save(args.out / "depth_v4_m.npy", depth_np)
    cv2.imwrite(str(args.out / "depth_v4_vis.png"), cv2.cvtColor(colorize_depth(depth_np), cv2.COLOR_RGB2BGR))
    blur_rgb = render_background_blur(rgb, depth_np, focus_m=args.focus_m, ramp_m=args.ramp_m, sigma_px=args.sigma_px)
    cv2.imwrite(str(args.out / "background_blur_v4.png"), cv2.cvtColor(blur_rgb, cv2.COLOR_RGB2BGR))
    meta = {
        "image": str(args.image),
        "shape_hw": list(depth_np.shape),
        "device": str(device),
        "merged_lora_layers": int(n_merged),
        "stage2_enabled": not args.skip_stage2,
        "gate_active_fraction": gate_frac,
        "predicted_fx_px": float(K_pred[0, 0]),
        "predicted_fy_px": float(K_pred[1, 1]),
        "depth_min_m": float(depth_np.min()),
        "depth_max_m": float(depth_np.max()),
        "elapsed_ms": elapsed_ms,
    }
    (args.out / "summary.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
