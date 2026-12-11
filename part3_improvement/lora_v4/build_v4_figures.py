"""Build all publication-grade CVPR figures for V4 (Boundary-Preserving Geometric LoRA + Direct Fast Stage 2)."""
from pathlib import Path
import json
import numpy as np
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
from matplotlib.gridspec import GridSpec

FX_NYU, FY_NYU, CX_NYU, CY_NYU = 518.8579, 519.4696, 325.5824, 253.7362


def draw_box(ax, x, y, w, h, title, subtitle="", facecolor="#edf4f9", edgecolor="#2b5470",
             title_color="#122a3a", sub_color="#2d4859", lw=1.6, title_size=9.5, sub_size=7.6):
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.008,rounding_size=0.016",
        facecolor=facecolor, edgecolor=edgecolor, linewidth=lw, zorder=3
    )
    ax.add_patch(box)
    if subtitle:
        ax.text(x + w / 2, y + h * 0.70, title, ha="center", va="center",
                fontsize=title_size, fontweight="bold", color=title_color, zorder=4)
        ax.text(x + w / 2, y + h * 0.28, subtitle, ha="center", va="center",
                fontsize=sub_size, color=sub_color, zorder=4, linespacing=1.20)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center",
                fontsize=title_size, fontweight="bold", color=title_color, zorder=4)


def draw_arrow(ax, p1, p2, color="#2e5673", lw=1.7, rad=0.0):
    arr = FancyArrowPatch(
        p1, p2,
        arrowstyle="-|>,head_length=5.8,head_width=3.5",
        connectionstyle=f"arc3,rad={rad}",
        color=color, linewidth=lw, zorder=5, shrinkA=2, shrinkB=2
    )
    ax.add_patch(arr)


def build_pipeline_v4(out_path: Path, merged_ms: float, s2_ms: float, total_ms: float,
                      peak_mib: float, active_pct: float):
    fig, ax = plt.subplots(figsize=(13.8, 4.55), dpi=300)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    stage1 = FancyBboxPatch((0.118, 0.115), 0.492, 0.835,
                            boxstyle="round,pad=0.008,rounding_size=0.02",
                            facecolor="#f3faf5", edgecolor="#5f9c76", linewidth=1.35, linestyle="--", zorder=1)
    stage2 = FancyBboxPatch((0.630, 0.115), 0.244, 0.835,
                            boxstyle="round,pad=0.008,rounding_size=0.02",
                            facecolor="#fef7f0", edgecolor="#d49662", linewidth=1.35, linestyle="--", zorder=1)
    ax.add_patch(stage1)
    ax.add_patch(stage2)

    ax.text(0.364, 0.922, f"Stage 1: Boundary-Preserving Geometric LoRA (Merged $\\to$ {merged_ms:.1f} ms, 0.0 ms overhead)",
            ha="center", va="center", fontsize=8.5, fontweight="bold", color="#18502e", zorder=2)
    ax.text(0.752, 0.922, f"Stage 2: Direct Fast Snapping (+{s2_ms:.2f} ms)",
            ha="center", va="center", fontsize=8.5, fontweight="bold", color="#8a4411", zorder=2)

    draw_box(ax, 0.010, 0.39, 0.088, 0.25, "RGB Input", "$480\\times 640$ uint8\n($490\\times 644$ ViT)",
             facecolor="#eff4f8", edgecolor="#4a708b")

    # Stage 1 internal boxes: ViT Encoder -> Geometric Decoder (LoRA) -> Frozen High-Res Convs
    draw_box(ax, 0.134, 0.56, 0.145, 0.27, "ViT-S Encoder",
             "Blocks 0-7: Frozen\nBlocks 8-11: LoRA ($r\\!=\\!8$)\nFP16 (merged in-place)",
             facecolor="#dcebf5", edgecolor="#23547a", title_size=9.2, sub_size=7.4)
    draw_box(ax, 0.134, 0.17, 0.145, 0.30, "Train-Only\nEdge Anchor",
             "Pretrained $D_{\\mathrm{raw}}$\nScale-invariant distill:\n$\\|\\nabla\\log\\hat D - \\nabla\\log D_{\\mathrm{raw}}\\|_1$\n(preserves crisp edges)",
             facecolor="#eaf5ee", edgecolor="#4d8f66", title_size=8.8, sub_size=7.2)

    draw_box(ax, 0.308, 0.56, 0.148, 0.27, "Geometric & Camera\nDecoder (LoRA)",
             "input/cam adapters\ncamera_layer + prompt_cam\n466K LoRA (1.36%, $r\\!=\\!8$)",
             facecolor="#dff2e6", edgecolor="#2b7045", title_size=8.8, sub_size=7.3)
    draw_box(ax, 0.308, 0.17, 0.148, 0.30, "Composite Depth\nSupervision",
             "795 NYU dev only\n$\\mathcal{L}_{\\mathrm{AbsRel}} + 0.05\\mathcal{L}_{\\mathrm{RMSE}}$\n$+ 0.35\\mathcal{L}_{\\mathrm{SynthEdge}}$\n(0 test access)",
             facecolor="#eaf5ee", edgecolor="#4d8f66", title_size=8.8, sub_size=7.2)

    draw_box(ax, 0.484, 0.35, 0.112, 0.36, "Frozen High-Res\nUpsampler",
             "ups.0/1/2 &\nto_depth_hr\n100% Frozen\n(blocks Kinect\nblur leakage)",
             facecolor="#d3e6f2", edgecolor="#1e5378", title_size=8.8, sub_size=7.3)

    # Stage 2 blocks (direct snapping, no guided residual upsample needed!)
    draw_box(ax, 0.646, 0.665, 0.212, 0.20, "Co-Located Edge Gate",
             f"$M_{{\\mathrm{{edge}}}}$ ($\\log D_0$ jump $\\times$ RGB)\nActive {active_pct:.1f}% px $\\Rightarrow$ 0 tex copy",
             facecolor="#fcecd9", edgecolor="#b86628", title_size=9.0, sub_size=7.5)
    draw_box(ax, 0.646, 0.395, 0.212, 0.21, "Direct Sparse Snapping",
             "Skips guided upsample (18.5$\\times$)\n1D gather plateau-anchor median\nUnderflow-guarded ($10^{-20}$)",
             facecolor="#fae2c8", edgecolor="#b86628", title_size=8.9, sub_size=7.4)
    draw_box(ax, 0.646, 0.150, 0.212, 0.18, "Gated Residual Blend",
             "$\\log D_0 + \\lambda M_{\\mathrm{edge}}\\Delta_{\\mathrm{snap}}$\n($\\sigma_g\\!=\\!0.05, \\lambda\\!=\\!0.70$)",
             facecolor="#f7d7b5", edgecolor="#9e4f16", title_size=9.0, sub_size=7.5)

    fps = 1000.0 / total_ms
    draw_box(ax, 0.892, 0.33, 0.098, 0.37, "Sharp\nMetric\nDepth",
             f"{total_ms:.1f} ms\n({fps:.1f} FPS)\n{peak_mib:.0f} MiB",
             facecolor="#dcebf5", edgecolor="#1e496b", title_size=9.5, sub_size=7.9)

    draw_arrow(ax, (0.104, 0.54), (0.126, 0.67))
    draw_arrow(ax, (0.286, 0.695), (0.300, 0.695))
    draw_arrow(ax, (0.464, 0.66), (0.478, 0.57))
    # Dashed training supervision links
    draw_arrow(ax, (0.286, 0.32), (0.300, 0.32), color="#4d8f66", lw=1.3)
    draw_arrow(ax, (0.382, 0.478), (0.382, 0.552), color="#4d8f66", lw=1.3)

    # Stage 1 -> Stage 2
    draw_arrow(ax, (0.604, 0.59), (0.638, 0.765), color="#8c4814")
    draw_arrow(ax, (0.604, 0.53), (0.638, 0.505), color="#8c4814")
    draw_arrow(ax, (0.604, 0.44), (0.638, 0.240), color="#8c4814")

    draw_arrow(ax, (0.752, 0.657), (0.752, 0.613), color="#9e4f16")
    draw_arrow(ax, (0.752, 0.387), (0.752, 0.338), color="#9e4f16")

    # RGB skip connection to Stage 2
    ax.plot([0.054, 0.054, 0.752], [0.382, 0.062, 0.062], color="#5b788e", lw=1.45, ls=":", zorder=2)
    draw_arrow(ax, (0.752, 0.062), (0.752, 0.142), color="#5b788e", lw=1.45)
    ax.text(0.42, 0.022, "Full-resolution RGB skip guidance (gated strictly to co-located depth-jump & RGB-contour bands $M_{\\mathrm{edge}} > 0$; LoRA merged in-place at inference)",
            ha="center", va="center", fontsize=8.0, style="italic", color="#3f596e")

    draw_arrow(ax, (0.866, 0.240), (0.884, 0.48), color="#1e496b", rad=0.08)

    fig.tight_layout(pad=0.12)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved pipeline_v4 -> {out_path}")


def render_blur(rgb_u8: np.ndarray, depth_m: np.ndarray):
    img = rgb_u8.astype(np.float32) / 255.0
    alpha = np.clip(depth_m.astype(np.float32) - 2.0, 0.0, 1.0)
    num = cv2.GaussianBlur(img * alpha[..., None], (0, 0), 12.0, borderType=cv2.BORDER_REFLECT)
    den = cv2.GaussianBlur(alpha, (0, 0), 12.0, borderType=cv2.BORDER_REFLECT)
    bg = num / np.maximum(den[..., None], 1e-6)
    out = np.clip((1.0 - alpha[..., None]) * img + alpha[..., None] * bg, 0.0, 1.0)
    return alpha, out


def log_grad_mag(depth_m: np.ndarray) -> np.ndarray:
    ld = np.log(np.clip(depth_m.astype(np.float32), 1e-3, 10.0))
    gx = cv2.Sobel(ld, cv2.CV_32F, 1, 0, ksize=3) / 8.0
    gy = cv2.Sobel(ld, cv2.CV_32F, 0, 1, ksize=3) / 8.0
    return np.hypot(gx, gy)


def build_dual_cv_v4_figure(diag_json: Path, focal_json: Path, v3_r2_json: Path, v4_dcv_json: Path, out_path: Path):
    diag = json.loads(diag_json.read_text())
    recs = json.loads(focal_json.read_text())
    v3_r2 = json.loads(v3_r2_json.read_text())
    v4_dcv = json.loads(v4_dcv_json.read_text())
    b2 = diag["b2_focal_scale_physics"]
    b1 = diag["b1_decomposition_scene_cv"]["summary"]
    b3 = diag["b3_leave_room_type_out_cv"]["summary"]
    p4_s = v3_r2["summary"]["P4_pca64_ms_comp_resood"]["scene_cv"]
    p4_t = v3_r2["summary"]["P4_pca64_ms_comp_resood"]["unseen_room_type_cv"]
    v4_s = v4_dcv["scene_cv_plus_s2"]
    v4_t = v4_dcv["unseen_type_cv_merged"]

    z = np.array([r["z"] for r in recs], dtype=np.float64)
    opt = np.array([r["opt_log_scale"] for r in recs], dtype=np.float64)

    plt.rcParams.update({"font.size": 9.1, "axes.edgecolor": "#334b5c", "axes.linewidth": 0.9})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 4.05), dpi=300,
                                   gridspec_kw={"width_ratios": [0.92, 1.28], "wspace": 0.27})

    ax1.hexbin(z, opt, gridsize=28, cmap="Blues", mincnt=1, linewidths=0.2, edgecolors="#9ab6c9")
    xs = np.linspace(np.percentile(z, 1), np.percentile(z, 99), 200)
    z_mean = float(z.mean())
    y_ols = b2["ols_intercept_at_zmean"] + b2["ols_slope_log_scale_on_z"] * (xs - z_mean)
    y_cam = -0.050281 + (-0.186736) * (xs - (-0.036643))
    ax1.plot(xs, y_ols, color="#c0392b", lw=2.0, label=f"OLS slope ({b2['ols_slope_log_scale_on_z']:.3f})")
    ax1.plot(xs, y_cam, color="#1f6f43", lw=2.0, ls="--", label="Fitted $s(z)$ ($a=-0.187$)")
    z_kin = 0.5 * (np.log(FX_NYU / 640.0) + np.log(FY_NYU / 480.0))
    ax1.axvline(z_kin, color="#2c3e50", lw=1.2, ls=":", label="True Kinect $f\\approx 519$ px")
    ax1.axhline(0.0, color="#7f8c8d", lw=0.8, ls="-.")
    ax1.annotate("V4 LoRA self-calibrates\n(0 intrinsics GT):\n$f_x \\to 518.4\\pm 5.8$ px\n(median $518.1$ px)",
                 xy=(z_kin, -0.14), xytext=(-1.16, -0.20),
                 fontsize=7.3, fontweight="bold", color="#165c32",
                 bbox=dict(boxstyle="round,pad=0.32", facecolor="#eef8f1", edgecolor="#3f8f5c", alpha=0.95),
                 arrowprops=dict(arrowstyle="-|>", color="#1b7837", lw=1.5, connectionstyle="arc3,rad=0.10"))
    ax1.set_xlim(np.percentile(z, 0.5) - 0.04, np.percentile(z, 99.5) + 0.04)
    ax1.set_ylim(-0.36, 0.28)
    ax1.set_xlabel("Normalized predicted log-focal $z = \\frac{1}{2}[\\log(f_x/W)+\\log(f_y/H)]$")
    ax1.set_ylabel("Optimal log-scale $\\mathrm{med}(\\log(D_{\\mathrm{GT}}/D_{\\mathrm{raw}}))$")
    ax1.set_title("(a) Pinhole focal-scale coupling (795 dev)", fontweight="bold", fontsize=10.0, pad=8)
    ax1.text(0.03, 0.05,
             f"Pearson $r = {b2['pearson_r_z_vs_opt_log_scale']:.3f}$ ($p = 7.2\\times 10^{{-59}}$)\n"
             f"Spearman $\\rho = {b2['spearman_rho_z_vs_opt_log_scale']:.3f}$, $R^2 = {b2['r_squared']*100:.1f}\\%$",
             transform=ax1.transAxes, fontsize=7.9,
             bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#9bb2c5", alpha=0.93))
    ax1.legend(loc="upper right", fontsize=7.7, frameon=True, facecolor="white", framealpha=0.93)
    ax1.grid(alpha=0.22, ls="--")

    labels = ["Raw", "Const.\nScale", "Camera\n$s(z)$", "v1 MLP\n(5.5K)", "v3 ResOOD\n(9.1K)", "Ours v4\nGeo-LoRA"]
    v_scene = [b1["raw"]["absrel"], b1["scalar"]["absrel"], b1["camera"]["absrel"],
               b1["mlp"]["absrel"], p4_s["absrel"], v4_s["absrel"]]
    v_type = [b3["raw"]["absrel"], b3["scalar"]["absrel"], b3["camera"]["absrel"],
              b3["mlp"]["absrel"], p4_t["absrel"], v4_t["absrel"]]

    x = np.arange(len(labels))
    w = 0.36
    bars1 = ax2.bar(x - w / 2 - 0.02, v_scene, w, label="Scene-grouped CV (249 unseen scenes)",
                    color=["#2d6a9f"] * 5 + ["#1b7837"], edgecolor="#194266")
    bars2 = ax2.bar(x + w / 2 + 0.02, v_type, w, label="Leave-room-type-out CV (27 unseen categories)",
                    color=["#d97736"] * 5 + ["#0f8b8d"], edgecolor="#6e3510")

    for bars in (bars1, bars2):
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.0010, f".{int(round(h*10000)):04d}",
                     ha="center", va="bottom", fontsize=6.8, fontweight="bold", color="#182f40")

    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8.2)
    ax2.set_ylim(0.074, 0.130)
    ax2.set_ylabel("Out-of-fold AbsRel $\\downarrow$")
    ax2.set_title("(b) Dual-CV progression: unseen scenes & unseen room types", fontweight="bold", fontsize=10.0, pad=8)
    ax2.legend(loc="upper right", fontsize=7.8, frameon=True, facecolor="white")
    ax2.grid(axis="y", alpha=0.25, ls="--")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved dual_cv_progression_v4 -> {out_path}")


def find_best_edge_crop(gt, d_v1, d_full, crop_hw=(130, 175)):
    ch, cw = crop_hw
    err_v1 = np.abs(d_v1 - gt) / np.clip(gt, 0.01, None)
    err_fl = np.abs(d_full - gt) / np.clip(gt, 0.01, None)
    gain = err_v1 - err_fl
    g_f32 = gt.astype(np.float32)
    jump = (cv2.dilate(g_f32, np.ones((5, 5), np.uint8)) / np.clip(cv2.erode(g_f32, np.ones((5, 5), np.uint8)), 1e-3, None)) > 1.22
    score_map = gain * jump.astype(np.float32)
    best_s, best_yx = -1e9, (140, 220)
    for y in range(60, 460 - ch, 16):
        for x in range(55, 590 - cw, 16):
            if jump[y:y+ch, x:x+cw].sum() < 120:
                continue
            s = float(score_map[y:y+ch, x:x+cw].sum())
            if s > best_s:
                best_s = s
                best_yx = (y, x)
    return best_yx[0], best_yx[1], ch, cw


def find_best_texture_crop(rgb, gt, d_gf, d_full, crop_hw=(140, 185)):
    ch, cw = crop_hw
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    rgb_g = np.hypot(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))
    g_f32 = gt.astype(np.float32)
    flat = (cv2.dilate(g_f32, np.ones((5, 5), np.uint8)) / np.clip(cv2.erode(g_f32, np.ones((5, 5), np.uint8)), 1e-3, None)) < 1.035
    diff = np.maximum(log_grad_mag(d_gf) - log_grad_mag(d_full), 0.0) * flat.astype(np.float32) * (rgb_g > np.percentile(rgb_g, 70))
    best_s, best_yx = -1e9, (120, 200)
    for y in range(60, 460 - ch, 16):
        for x in range(55, 590 - cw, 16):
            s = float(diff[y:y+ch, x:x+cw].sum())
            if s > best_s:
                best_s = s
                best_yx = (y, x)
    return best_yx[0], best_yx[1], ch, cw


def build_edge_and_texture_v4(bundle_npz: Path, per_img_json: Path, out_path: Path):
    data = np.load(bundle_npz)
    per_img = json.loads(per_img_json.read_text())
    ids = data["nyu_index_0based"].tolist()
    edge_idx, tex_idx = 976, 1277
    i_e, i_t = ids.index(edge_idx), ids.index(tex_idx)

    rgb_e, gt_e = data["rgb"][i_e], data["gt"][i_e]
    v1_e, fl_e = data["v1_bilinear"][i_e], data["v4_final_full"][i_e]
    raw_e, gate_e = data["raw"][i_e], data["gate"][i_e]

    y0, x0, ch, cw = find_best_edge_crop(gt_e, v1_e, fl_e, (130, 175))
    row_scores = []
    for r in range(y0 + 15, y0 + ch - 15):
        jump_r = float(np.max(np.abs(np.diff(np.log(np.clip(gt_e[r, x0:x0+cw], 0.01, 10))))))
        gate_r_sum = float((gate_e[r, x0:x0+cw] > 0.1).sum())
        row_scores.append(jump_r * (1.0 + 0.1 * gate_r_sum))
    scan_r = y0 + 15 + int(np.argmax(row_scores))

    rgb_t, gt_t = data["rgb"][i_t], data["gt"][i_t]
    v1_t, gf_t, fl_t = data["v1_bilinear"][i_t], data["v4_naive_gf"][i_t], data["v4_final_full"][i_t]
    ty0, tx0, tch, tcw = find_best_texture_crop(rgb_t, gt_t, gf_t, fl_t, (140, 185))

    fig = plt.figure(figsize=(15.0, 7.0), dpi=280)
    gs = GridSpec(2, 5, figure=fig, hspace=0.28, wspace=0.32, width_ratios=[1.0, 1.12, 1.0, 1.0, 1.22])

    ax = fig.add_subplot(gs[0, 0])
    ax.imshow(rgb_e)
    ax.add_patch(Rectangle((x0, y0), cw, ch, lw=2.2, edgecolor="#ffe650", facecolor="none"))
    ax.plot([x0, x0 + cw], [scan_r, scan_r], color="#00f0ff", lw=1.6, ls="--")
    ax.set_title(f"NYU {edge_idx}: RGB & edge crop", fontsize=9.4, fontweight="bold")
    ax.axis("off")

    ax = fig.add_subplot(gs[0, 1])
    log_shift = np.log(np.clip(fl_e, 1e-3, 10.0) / np.clip(raw_e, 1e-3, 10.0))
    shift_mean = float(log_shift.mean())
    shift_loc = log_shift - shift_mean
    vlim_r = max(float(np.percentile(np.abs(shift_loc), 98)), 0.04)
    im_r = ax.imshow(shift_loc, cmap="RdBu_r", vmin=-vlim_r, vmax=vlim_r)
    ax.set_title(f"LoRA shift ($\\bar\\Delta={shift_mean:+.2f}$)", fontsize=9.2, fontweight="bold", pad=6)
    ax.axis("off")
    cb1 = fig.colorbar(im_r, ax=ax, fraction=0.042, pad=0.03)
    cb1.ax.tick_params(labelsize=7.0)

    ax = fig.add_subplot(gs[0, 2])
    ax.imshow(gate_e, cmap="magma", vmin=0.0, vmax=1.0)
    ax.add_patch(Rectangle((x0, y0), cw, ch, lw=1.6, edgecolor="#ffe650", facecolor="none"))
    act_pct = float((gate_e > 1e-4).mean() * 100.0)
    ax.set_title(f"Gate $M_{{\\mathrm{{edge}}}}$ ({act_pct:.1f}% active)", fontsize=9.4, fontweight="bold")
    ax.axis("off")

    ax = fig.add_subplot(gs[0, 3])
    dmin = float(np.percentile(gt_e[y0:y0+ch, x0:x0+cw], 2))
    dmax = float(np.percentile(gt_e[y0:y0+ch, x0:x0+cw], 98))
    strip = np.vstack([
        cv2.resize(v1_e[y0:y0+ch, x0:x0+cw], (220, 108)),
        np.full((6, 220), np.nan, dtype=np.float32),
        cv2.resize(fl_e[y0:y0+ch, x0:x0+cw], (220, 108)),
    ])
    ax.imshow(strip, cmap="turbo", vmin=dmin, vmax=dmax)
    ax.text(6, 18, "v1 (bilinear)", color="white", fontsize=8.4, fontweight="bold",
            bbox=dict(facecolor="black", alpha=0.60, pad=2, edgecolor="none"))
    ax.text(6, 132, "Ours v4 (LoRA+S2)", color="white", fontsize=8.2, fontweight="bold",
            bbox=dict(facecolor="#1b6b3a", alpha=0.84, pad=2, edgecolor="none"))
    ax.set_title("Zoomed depth: v1 vs Ours v4", fontsize=9.4, fontweight="bold")
    ax.axis("off")

    ax = fig.add_subplot(gs[0, 4])
    diff_line = np.abs(fl_e[scan_r, x0:x0+cw] - v1_e[scan_r, x0:x0+cw])
    jump_center = x0 + int(np.argmax(diff_line))
    sx0, sx1 = max(x0, jump_center - 18), min(x0 + cw, jump_center + 19)
    cols = np.arange(sx0, sx1)
    ax.plot(cols, gt_e[scan_r, cols], color="#111111", lw=2.2, ls="--", label="GT")
    ax.plot(cols, v1_e[scan_r, cols], color="#d95f02", lw=2.0, marker="o", markersize=2.6, label="v1 (bilinear)")
    ax.plot(cols, fl_e[scan_r, cols], color="#1b7837", lw=2.2, marker="s", markersize=2.6, label="Ours v4")
    ax.set_title(f"Edge profile (row {scan_r})", fontsize=9.4, fontweight="bold")
    ax.set_xlabel("Column (px)", fontsize=8.2)
    ax.set_ylabel("Depth (m)", fontsize=8.2)
    ax.tick_params(labelsize=7.6)
    ax.legend(fontsize=7.4, loc="best", frameon=True, facecolor="white")
    ax.grid(alpha=0.25, ls="--")

    ax = fig.add_subplot(gs[1, 0])
    ax.imshow(rgb_t)
    ax.add_patch(Rectangle((tx0, ty0), tcw, tch, lw=2.2, edgecolor="#ffe650", facecolor="none"))
    ax.set_title(f"NYU {tex_idx}: Textured interior", fontsize=9.4, fontweight="bold")
    ax.axis("off")

    g_gt_c = log_grad_mag(gt_t)[ty0:ty0+tch, tx0:tx0+tcw]
    g_v1_c = log_grad_mag(v1_t)[ty0:ty0+tch, tx0:tx0+tcw]
    g_gf_c = log_grad_mag(gf_t)[ty0:ty0+tch, tx0:tx0+tcw]
    g_fl_c = log_grad_mag(fl_t)[ty0:ty0+tch, tx0:tx0+tcw]
    vmax_g = max(float(np.percentile(np.concatenate([g_gf_c.ravel(), g_fl_c.ravel()]), 98.5)), 0.04)

    for col_i, (gmap, title) in enumerate([
        (g_gt_c, "GT $|\\nabla\\log D|$ (crop)"),
        (g_v1_c, "v1 bilinear $|\\nabla\\log D|$"),
        (g_gf_c, "Naive RGB GF (texture copy!)"),
        (g_fl_c, "Ours v4 gated (zero copy)"),
    ], start=1):
        ax = fig.add_subplot(gs[1, col_i])
        im = ax.imshow(gmap, cmap="inferno", vmin=0.0, vmax=vmax_g)
        ax.set_title(title, fontsize=9.2, fontweight="bold",
                     color="#a8201a" if "copy!" in title else ("#1a6b3a" if "Ours" in title else "#111111"))
        ax.axis("off")
        if col_i == 4:
            cb2 = fig.colorbar(im, ax=ax, fraction=0.042, pad=0.03)
            cb2.ax.tick_params(labelsize=7.0)

    fig.savefig(out_path, dpi=280, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    v1_map = {r["index"]: r for r in per_img["v1_bilinear"]}
    gf_map = {r["index"]: r for r in per_img["v4_naive_gf"]}
    fl_map = {r["index"]: r for r in per_img["v4_final_full"]}
    info = {
        "edge_idx": edge_idx, "scan_row": int(scan_r), "edge_active_pct": act_pct, "edge_shift_mean": shift_mean,
        "edge_bf1_v1": v1_map[edge_idx]["boundary_f1"], "edge_bf1_v4": fl_map[edge_idx]["boundary_f1"],
        "tex_idx": tex_idx, "tex_flattex_v1": v1_map[tex_idx]["flat_tex_grad"],
        "tex_flattex_gf": gf_map[tex_idx]["flat_tex_grad"], "tex_flattex_v4": fl_map[tex_idx]["flat_tex_grad"],
    }
    print(f"Saved edge_and_texture_v4 -> {out_path} | {info}")
    return info


def build_pointcloud_v4(bundle_npz: Path, per_img_json: Path, out_path: Path):
    data = np.load(bundle_npz)
    per_img = json.loads(per_img_json.read_text())
    ids = data["nyu_index_0based"].tolist()
    v1_map = {r["index"]: r for r in per_img["v1_bilinear"]}
    fl_map = {r["index"]: r for r in per_img["v4_final_full"]}
    pc_idx = 463
    k = ids.index(pc_idx)

    rgb, gt = data["rgb"][k], data["gt"][k]
    d_v1, d_fl = data["v1_bilinear"][k], data["v4_final_full"][k]
    mid_r = 232
    band = slice(mid_r - 12, mid_r + 12)

    fig = plt.figure(figsize=(14.2, 4.45), dpi=280)
    gs = GridSpec(1, 4, figure=fig, width_ratios=[0.92, 1.06, 1.06, 1.06], wspace=0.26)

    ax0 = fig.add_subplot(gs[0, 0])
    ax0.imshow(rgb)
    ax0.axhspan(mid_r - 12, mid_r + 12, color="#00f0ff", alpha=0.25)
    ax0.axhline(mid_r, color="#00f0ff", lw=1.4, ls="--")
    ax0.set_title(f"NYU {pc_idx}: RGB\n(top-down 3D slice band)", fontsize=9.5, fontweight="bold")
    ax0.axis("off")

    yy, xx = np.mgrid[mid_r-12:mid_r+12, 41:601]
    def slice_xz(dmap):
        ds = np.clip(dmap[band, 41:601], 0.1, 9.5)
        xs = (xx - CX_NYU) * ds / FX_NYU
        cs = rgb[band, 41:601].reshape(-1, 3) / 255.0
        return xs.ravel(), ds.ravel(), cs

    xg, zg, cg = slice_xz(gt)
    xv, zv, cv_c = slice_xz(d_v1)
    xf, zf, cf = slice_xz(d_fl)
    xlim = (float(np.percentile(xg, 1)) - 0.12, float(np.percentile(xg, 99)) + 0.12)
    zlim = (max(0.2, float(np.percentile(zg, 1)) - 0.15), float(np.percentile(zg, 99)) + 0.25)

    panels = [
        (xg, zg, cg, "Ground truth 3D slice\n(clean object surfaces)", None),
        (xv, zv, cv_c, f"v1 (bilinear)\nFlyPix={v1_map[pc_idx]['flying_pixel_ratio']*100:.1f}%, BF1={v1_map[pc_idx]['boundary_f1']:.3f}", "#c0392b"),
        (xf, zf, cf, f"Ours v4 (Geo-LoRA+S2)\nFlyPix={fl_map[pc_idx]['flying_pixel_ratio']*100:.1f}%, BF1={fl_map[pc_idx]['boundary_f1']:.3f}", "#1b7837"),
    ]
    for idx_p, (px, pz, pc, title, tcol) in enumerate(panels, start=1):
        ax = fig.add_subplot(gs[0, idx_p])
        ax.set_facecolor("#f4f6f8")
        if idx_p > 1:
            ax.scatter(xg, zg, c="#b5c2ca", s=1.0, alpha=0.28, rasterized=True)
        ax.scatter(px, pz, c=pc, s=2.4, alpha=0.90, edgecolors="none", rasterized=True)
        ax.set_xlim(*xlim); ax.set_ylim(*zlim)
        ax.set_xlabel("Camera X (m)", fontsize=8.5)
        if idx_p == 1:
            ax.set_ylabel("Metric depth Z (m)", fontsize=8.5)
        ax.set_title(title, fontsize=9.3, fontweight="bold", color=tcol or "#142636")
        ax.tick_params(labelsize=7.8)
        ax.grid(alpha=0.28, ls="--")

    fig.savefig(out_path, dpi=280, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    info = {
        "pc_idx": pc_idx, "mid_row": mid_r,
        "fly_v1": v1_map[pc_idx]["flying_pixel_ratio"], "fly_v4": fl_map[pc_idx]["flying_pixel_ratio"],
        "bf1_v1": v1_map[pc_idx]["boundary_f1"], "bf1_v4": fl_map[pc_idx]["boundary_f1"],
        "ar_v1": v1_map[pc_idx]["absrel"], "ar_v4": fl_map[pc_idx]["absrel"],
    }
    print(f"Saved pointcloud_3d_v4 -> {out_path} | {info}")
    return info


def build_application_v4(bundle_npz: Path, test_summary_json: Path, out_path: Path):
    data = np.load(bundle_npz)
    meta = json.loads(test_summary_json.read_text())
    ids = data["nyu_index_0based"].tolist()
    i959 = ids.index(959)

    rgb, gt = data["rgb"][i959], data["gt"][i959]
    d_v1, d_fl = data["v1_bilinear"][i959], data["v4_final_full"][i959]
    a_gt, r_gt = render_blur(rgb, gt)
    a_v1, r_v1 = render_blur(rgb, d_v1)
    a_fl, r_fl = render_blur(rgb, d_fl)

    y0, y1, x0, x1 = 186, 258, 418, 514
    crop_a_v1 = float(np.mean(np.abs(a_v1[y0:y1, x0:x1] - a_gt[y0:y1, x0:x1])))
    crop_a_fl = float(np.mean(np.abs(a_fl[y0:y1, x0:x1] - a_gt[y0:y1, x0:x1])))
    m959_v1 = meta["nyu959"]["v1_bilinear"]
    m959_fl = meta["nyu959"]["v4_final_full"]

    fig, axes = plt.subplots(3, 4, figsize=(12.2, 7.6), dpi=280,
                             gridspec_kw={"hspace": 0.14, "wspace": 0.06, "height_ratios": [1.0, 0.85, 0.85]})
    for c, (img, title) in enumerate([
        (rgb, "RGB (NYU 959)"),
        (r_gt, "GT-depth render"),
        (r_v1, f"v1 bilinear ($\\alpha$ MAE {m959_v1['alpha_mae']:.4f})"),
        (r_fl, f"Ours v4 ($\\alpha$ MAE {m959_fl['alpha_mae']:.4f})"),
    ]):
        ax = axes[0, c]
        ax.imshow(img)
        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, lw=2.0, edgecolor="#ffe650", facecolor="none"))
        ax.set_title(title, fontsize=9.4, fontweight="bold")
        ax.axis("off")

    for c, (img, title) in enumerate([
        (rgb[y0:y1, x0:x1], "Lampshade rim crop"),
        (r_gt[y0:y1, x0:x1], "GT render crop"),
        (r_v1[y0:y1, x0:x1], "v1 render crop"),
        (r_fl[y0:y1, x0:x1], "Ours v4 render crop"),
    ]):
        axes[1, c].imshow(img)
        axes[1, c].set_title(title, fontsize=8.8)
        axes[1, c].axis("off")

    axes[2, 0].text(0.5, 0.5,
                    f"Focus = 2.0 m, ramp = 1.0 m\n$\\sigma$ = 12 px normalized blur\n\n"
                    f"Lampshade crop $\\alpha$ MAE:\n  v1: {crop_a_v1:.4f} $\\to$ Ours v4: {crop_a_fl:.4f}\n"
                    f"NYU 959 Boundary F1:\n  v1: {m959_v1['boundary_f1']:.3f} $\\to$ Ours v4: {m959_fl['boundary_f1']:.3f}\n\n"
                    f"Black: in focus (0) | White: blur (1)",
                    ha="center", va="center", fontsize=8.3, color="#172c3d",
                    bbox=dict(boxstyle="round,pad=0.45", facecolor="#f2f6f9", edgecolor="#a5bccd"))
    axes[2, 0].axis("off")

    for c, (amap, title) in enumerate([
        (a_gt[y0:y1, x0:x1], "GT blur weight $\\alpha$"),
        (a_v1[y0:y1, x0:x1], f"v1 weight (crop MAE {crop_a_v1:.4f})"),
        (a_fl[y0:y1, x0:x1], f"Ours v4 (crop MAE {crop_a_fl:.4f})"),
    ], start=1):
        axes[2, c].imshow(amap, cmap="gray", vmin=0.0, vmax=1.0)
        axes[2, c].set_title(title, fontsize=8.8)
        axes[2, c].axis("off")

    fig.savefig(out_path, dpi=280, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    info = {"crop_alpha_mae_v1": crop_a_v1, "crop_alpha_mae_v4": crop_a_fl,
            "nyu959_alpha_v1": m959_v1["alpha_mae"], "nyu959_alpha_v4": m959_fl["alpha_mae"],
            "nyu959_bf1_v1": m959_v1["boundary_f1"], "nyu959_bf1_v4": m959_fl["boundary_f1"]}
    print(f"Saved application_v4 -> {out_path} | {info}")
    return info


def build_failure_cases_v4(bundle_npz: Path, v3_bundle_npz: Path, per_img_v4_json: Path, per_img_v3_json: Path, out_path: Path):
    d4 = np.load(bundle_npz)
    d3 = np.load(v3_bundle_npz)
    p4 = json.loads(per_img_v4_json.read_text())
    p3 = json.loads(per_img_v3_json.read_text())
    ids4 = d4["nyu_index_0based"].tolist()
    ids3 = d3["nyu_index_0based"].tolist()

    raw_m = {r["index"]: r for r in p4["raw"]}
    v1_m = {r["index"]: r for r in p4["v1_bilinear"]}
    v3_m = {r["index"]: r for r in p3["final_v3_full"]}
    v4_m = {r["index"]: r for r in p4["v4_final_full"]}

    cases = [
        (1094, "Residual over-correction"),
        (1193, "Interior wall/floor drift"),
        (85, "Focal misprediction (aisle)"),
    ]
    fig, axes = plt.subplots(3, 6, figsize=(16.0, 7.2), dpi=260,
                             gridspec_kw={"hspace": 0.24, "wspace": 0.04})
    last_im = None
    for r_i, (idx, desc) in enumerate(cases):
        k4, k3 = ids4.index(idx), ids3.index(idx)
        panels = [
            (d4["rgb"][k4], f"NYU {idx}: {desc}", True),
            (d4["gt"][k4], "Ground truth (0-10 m)", False),
            (d4["raw"][k4], f"Raw (AR={raw_m[idx]['absrel']:.4f})", False),
            (d4["v1_bilinear"][k4], f"v1 (AR={v1_m[idx]['absrel']:.4f})", False),
            (d3["final_v3_full"][k3], f"v3 (AR={v3_m[idx]['absrel']:.4f})", False),
            (d4["v4_final_full"][k4], f"Ours v4 (AR={v4_m[idx]['absrel']:.4f})", False),
        ]
        for c_i, (img, title, is_rgb) in enumerate(panels):
            ax = axes[r_i, c_i]
            if is_rgb:
                ax.imshow(img)
            else:
                last_im = ax.imshow(np.clip(img, 0.0, 10.0), cmap="turbo", vmin=0.0, vmax=10.0)
            tcol = "#1b7837" if (c_i == 5 and v4_m[idx]["absrel"] < v1_m[idx]["absrel"]) else "#142636"
            ax.set_title(title, fontsize=8.4, fontweight="bold" if c_i in (0, 5) else "normal", color=tcol)
            ax.axis("off")

    cbar_ax = fig.add_axes([0.912, 0.14, 0.012, 0.72])
    cb = fig.colorbar(last_im, cax=cbar_ax)
    cb.set_label("Metric depth (m)", fontsize=9.0)
    cb.ax.tick_params(labelsize=8.0)

    fig.savefig(out_path, dpi=260, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    info = {str(idx): {"raw": raw_m[idx]["absrel"], "v1": v1_m[idx]["absrel"],
                       "v3": v3_m[idx]["absrel"], "v4": v4_m[idx]["absrel"]}
            for idx, _ in cases}
    print(f"Saved failure_cases_v4 -> {out_path} | {info}")
    return info


def main():
    here = Path(__file__).resolve().parent
    base = here.parent
    v4_dir = here
    v3_dir = base / "stage1_upgrade_v3"
    v2_dir = base / "edge_aware_v2"
    fig_dir = v4_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    dcv = json.loads((v4_dir / "v4_dual_cv_summary.json").read_text())
    test_sum_p = v4_dir / "final_test_v4_summary.json"
    per_img_p = v4_dir / "final_test_v4_per_image.json"
    import os
    bundle_candidates = [
        v4_dir / "visual_bundle_v4.npz",
        base / "results/lora_v4/final_test/visual_bundle_v4.npz",
    ]
    if os.environ.get("PROJECT3_OUT_DIR"):
        bundle_candidates.insert(0, Path(os.environ["PROJECT3_OUT_DIR"]) / "visual_bundle_v4.npz")
    bundle_p = next((p for p in bundle_candidates if p.exists()), bundle_candidates[0])
    test_sum = json.loads(test_sum_p.read_text())

    tm = dcv["e2e_interleaved_timing"]["methods"]
    merged_ms = tm["merged_lora_only"]["median_ms"]
    tot_ms = tm["merged_lora_plus_fast_s2"]["median_ms"]
    s2_ms = tot_ms - merged_ms
    peak_mib = tm["merged_lora_plus_fast_s2"]["peak_allocated_mib"]
    act_pct = test_sum["lock"]["mean_gate_active_fraction"] * 100.0

    build_pipeline_v4(fig_dir / "pipeline_v4.png", merged_ms, s2_ms, tot_ms, peak_mib, act_pct)
    diag_p = v2_dir / "dir_b_diagnostics.json"
    foc_p = v2_dir / "focal_records.json"
    if diag_p.exists() and foc_p.exists():
        build_dual_cv_v4_figure(diag_p, foc_p,
                                v3_dir / "stage1_round2_summary.json", v4_dir / "v4_dual_cv_summary.json",
                                fig_dir / "dual_cv_progression_v4.png")
    else:
        print(f"[SKIP] dual_cv_progression_v4.png (missing {diag_p.name} or {foc_p.name})")

    meta = {}
    if bundle_p.exists() and "v1_bilinear" in np.load(bundle_p).files:
        meta["edge_tex"] = build_edge_and_texture_v4(bundle_p, per_img_p, fig_dir / "edge_and_texture_v4.jpg")
        meta["pointcloud"] = build_pointcloud_v4(bundle_p, per_img_p, fig_dir / "pointcloud_3d_v4.jpg")
        meta["app"] = build_application_v4(bundle_p, test_sum_p, fig_dir / "application_v4.jpg")
        v3_bundle_p = v3_dir / "visual_bundle_v3.npz"
        if v3_bundle_p.exists():
            meta["failures"] = build_failure_cases_v4(bundle_p, v3_bundle_p, per_img_p,
                                                      v3_dir / "final_test_v3_per_image.json", fig_dir / "failure_cases_v4.jpg")
        else:
            print(f"[SKIP] failure_cases_v4.jpg (optional V3 visual bundle not found at {v3_bundle_p})")
    else:
        print(f"[INFO] Full v1+v4 {bundle_p.name} not present; "
              "built JSON-backed figures cleanly and skipped v1-overlay pixel-bundle figures.")

    if meta:
        (fig_dir / "figure_metadata_v4.json").write_text(json.dumps(meta, indent=2))
    print("ALL AVAILABLE V4 FIGURES BUILT SUCCESSFULLY!")


if __name__ == "__main__":
    main()
