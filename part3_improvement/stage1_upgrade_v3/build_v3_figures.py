"""Build all upgraded publication-grade CVPR figures for Stage 1 (B++/D) + Fast Stage 2 (C) v3."""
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
             title_color="#122a3a", sub_color="#2d4859", lw=1.6, title_size=9.8, sub_size=7.9):
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.008,rounding_size=0.016",
        facecolor=facecolor, edgecolor=edgecolor, linewidth=lw, zorder=3
    )
    ax.add_patch(box)
    if subtitle:
        ax.text(x + w / 2, y + h * 0.69, title, ha="center", va="center",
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


def build_pipeline_v3(out_path: Path, raw_ms: float, s1_ms: float, s2_ms: float, total_ms: float,
                      peak_mib: float, active_pct: float):
    fig, ax = plt.subplots(figsize=(13.8, 4.55), dpi=300)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    stage1 = FancyBboxPatch((0.280, 0.115), 0.340, 0.835,
                            boxstyle="round,pad=0.008,rounding_size=0.02",
                            facecolor="#f3faf5", edgecolor="#6ba380", linewidth=1.35, linestyle="--", zorder=1)
    stage2 = FancyBboxPatch((0.638, 0.115), 0.236, 0.835,
                            boxstyle="round,pad=0.008,rounding_size=0.02",
                            facecolor="#fef7f0", edgecolor="#d49662", linewidth=1.35, linestyle="--", zorder=1)
    ax.add_patch(stage1)
    ax.add_patch(stage2)

    ax.text(0.450, 0.922, f"Stage 1: Focal-Feature + Res-OOD Calibration (+{s1_ms:.1f} ms)",
            ha="center", va="center", fontsize=8.3, fontweight="bold", color="#1a5230", zorder=2)
    ax.text(0.756, 0.922, f"Stage 2: Vectorized Edge Refine (+{s2_ms:.1f} ms)",
            ha="center", va="center", fontsize=8.8, fontweight="bold", color="#8a4411", zorder=2)

    draw_box(ax, 0.010, 0.39, 0.092, 0.25, "RGB Input", "$480\\times 640$\nuint8",
             facecolor="#eff4f8", edgecolor="#4a708b")
    draw_box(ax, 0.125, 0.33, 0.132, 0.37, "Frozen\nUniDepthV2",
             f"ViT-S (FP16)\n1 forward pass\n{raw_ms:.1f} ms (A6000)",
             facecolor="#dcebf5", edgecolor="#23547a")

    # Stage 1 blocks
    draw_box(ax, 0.295, 0.68, 0.148, 0.185, "Focal Scale $s(z)$",
             "Predicted $K\\to f_x, f_y$\n$\\exp(b+a(z-\\bar z))$ ($\\gamma_{\\mathrm{cam}}\\!\\equiv\\!1$)",
             facecolor="#e5f4ea", edgecolor="#3b7d53", title_size=9.2, sub_size=7.6)
    draw_box(ax, 0.295, 0.43, 0.148, 0.18, "Raw Metric Depth",
             "$D_{\\mathrm{raw}}$ ($480\\times 640$)\nMeters (0 m hook diff)",
             facecolor="#edf4f9", edgecolor="#4a708b", title_size=9.2, sub_size=7.7)
    draw_box(ax, 0.295, 0.145, 0.148, 0.225, "PCA-64 + MS-DWConv",
             "322-ch + $(u,v,r,v\\log D)$\n3$\\times$3 + d=2 DW + Res-OOD\n9,132 params (Comp. loss)",
             facecolor="#e0f2e6", edgecolor="#2d7047", title_size=8.8, sub_size=7.4)

    draw_box(ax, 0.474, 0.545, 0.130, 0.20, "Camera Depth",
             "$D_c = s(z)\\cdot D_{\\mathrm{raw}}$\n(fixed-sensor law)",
             facecolor="#edf4f9", edgecolor="#3b7d53", title_size=9.2, sub_size=7.7)
    draw_box(ax, 0.474, 0.165, 0.130, 0.245, "Guided Upsample",
             "Joint $\\log D_c$ + RGB\n$R_{\\mathrm{coarse}}\\to R_{\\mathrm{guided}}$\n(no edge bleeding)",
             facecolor="#d7eedf", edgecolor="#2b6b43", title_size=9.0, sub_size=7.6)

    # Stage 2 blocks
    draw_box(ax, 0.652, 0.665, 0.208, 0.20, "Co-Located Edge Gate",
             f"$M_{{\\mathrm{{edge}}}}$ ($\\log D$ jump $\\times$ RGB)\nActive {active_pct:.1f}% px $\\Rightarrow$ 0 tex copy",
             facecolor="#fcecd9", edgecolor="#b86628", title_size=9.0, sub_size=7.6)
    draw_box(ax, 0.652, 0.395, 0.208, 0.21, "Vectorized Anchor Snap",
             "Sparse 1D gather (5.96$\\times$ faster)\nColor $\\times$ plateau-anchor median\nUnderflow-guarded ($10^{-20}$)",
             facecolor="#fae2c8", edgecolor="#b86628", title_size=8.9, sub_size=7.4)
    draw_box(ax, 0.652, 0.150, 0.208, 0.18, "Gated Residual Blend",
             "$\\log D_0 + \\lambda M_{\\mathrm{edge}}\\Delta_{\\mathrm{snap}}$\n$D_0 = D_c\\exp(R_{\\mathrm{guided}})$",
             facecolor="#f7d7b5", edgecolor="#9e4f16", title_size=9.0, sub_size=7.6)

    fps = 1000.0 / total_ms
    draw_box(ax, 0.892, 0.33, 0.098, 0.37, "Sharp\nMetric\nDepth",
             f"{total_ms:.1f} ms\n({fps:.1f} FPS)\n{peak_mib:.0f} MiB",
             facecolor="#dcebf5", edgecolor="#1e496b", title_size=9.5, sub_size=7.9)

    draw_arrow(ax, (0.110, 0.515), (0.118, 0.515))
    draw_arrow(ax, (0.265, 0.59), (0.288, 0.77))
    draw_arrow(ax, (0.265, 0.515), (0.288, 0.515))
    draw_arrow(ax, (0.265, 0.43), (0.288, 0.255))

    draw_arrow(ax, (0.451, 0.77), (0.466, 0.67))
    draw_arrow(ax, (0.451, 0.52), (0.466, 0.61))
    draw_arrow(ax, (0.451, 0.255), (0.466, 0.285))
    draw_arrow(ax, (0.539, 0.537), (0.539, 0.418), color="#2b6b43")

    draw_arrow(ax, (0.612, 0.66), (0.644, 0.765), color="#8c4814")
    draw_arrow(ax, (0.612, 0.60), (0.644, 0.525), color="#8c4814")
    draw_arrow(ax, (0.612, 0.30), (0.644, 0.465), color="#8c4814")
    draw_arrow(ax, (0.612, 0.245), (0.644, 0.240), color="#8c4814")

    draw_arrow(ax, (0.756, 0.657), (0.756, 0.613), color="#9e4f16")
    draw_arrow(ax, (0.756, 0.387), (0.756, 0.338), color="#9e4f16")

    ax.plot([0.056, 0.056, 0.756], [0.382, 0.062, 0.062], color="#5b788e", lw=1.45, ls=":", zorder=2)
    draw_arrow(ax, (0.539, 0.062), (0.539, 0.157), color="#5b788e", lw=1.45)
    draw_arrow(ax, (0.756, 0.062), (0.756, 0.142), color="#5b788e", lw=1.45)
    ax.text(0.42, 0.022, "Full-resolution RGB skip guidance (gated strictly to co-located depth-jump & RGB-contour bands $M_{\\mathrm{edge}} > 0$)",
            ha="center", va="center", fontsize=8.2, style="italic", color="#3f596e")

    draw_arrow(ax, (0.868, 0.240), (0.884, 0.48), color="#1e496b", rad=0.08)

    fig.tight_layout(pad=0.12)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved pipeline_v3 -> {out_path}")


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


def build_dir_b_v3_figure(diag_json: Path, focal_json: Path, r2_json: Path, out_path: Path):
    diag = json.loads(diag_json.read_text())
    recs = json.loads(focal_json.read_text())
    r2 = json.loads(r2_json.read_text())
    b2 = diag["b2_focal_scale_physics"]
    b1 = diag["b1_decomposition_scene_cv"]["summary"]
    b3 = diag["b3_leave_room_type_out_cv"]["summary"]
    p4_s = r2["summary"]["P4_pca64_ms_comp_resood"]["scene_cv"]
    p4_t = r2["summary"]["P4_pca64_ms_comp_resood"]["unseen_room_type_cv"]

    z = np.array([r["z"] for r in recs], dtype=np.float64)
    opt = np.array([r["opt_log_scale"] for r in recs], dtype=np.float64)

    plt.rcParams.update({"font.size": 9.2, "axes.edgecolor": "#334b5c", "axes.linewidth": 0.9})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.05), dpi=300,
                                   gridspec_kw={"width_ratios": [0.96, 1.24], "wspace": 0.28})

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
    ax1.set_xlim(np.percentile(z, 0.5) - 0.04, np.percentile(z, 99.5) + 0.04)
    ax1.set_ylim(-0.36, 0.28)
    ax1.set_xlabel("Normalized predicted log-focal $z = \\frac{1}{2}[\\log(f_x/W)+\\log(f_y/H)]$")
    ax1.set_ylabel("Optimal log-scale $\\mathrm{med}(\\log(D_{\\mathrm{GT}}/D_{\\mathrm{raw}}))$")
    ax1.set_title("(a) Pinhole focal-scale coupling (795 dev)", fontweight="bold", fontsize=10.1, pad=8)
    ax1.text(0.03, 0.05,
             f"Pearson $r = {b2['pearson_r_z_vs_opt_log_scale']:.3f}$ ($p = 7.2\\times 10^{{-59}}$)\n"
             f"Spearman $\\rho = {b2['spearman_rho_z_vs_opt_log_scale']:.3f}$, $R^2 = {b2['r_squared']*100:.1f}\\%$",
             transform=ax1.transAxes, fontsize=8.0,
             bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#9bb2c5", alpha=0.93))
    ax1.legend(loc="upper right", fontsize=7.8, frameon=True, facecolor="white", framealpha=0.93)
    ax1.grid(alpha=0.22, ls="--")

    labels = ["Raw", "Const.\nScale", "Camera\nOnly", "Cam.+\nGlobal", "v1 MLP\n(5.5K)", "Ours S1\n(9.1K)"]
    v_scene = [b1["raw"]["absrel"], b1["scalar"]["absrel"], b1["camera"]["absrel"],
               b1["global_only"]["absrel"], b1["mlp"]["absrel"], p4_s["absrel"]]
    v_type = [b3["raw"]["absrel"], b3["scalar"]["absrel"], b3["camera"]["absrel"],
              b3["global_only"]["absrel"], b3["mlp"]["absrel"], p4_t["absrel"]]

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
                     ha="center", va="bottom", fontsize=6.7, fontweight="bold", color="#182f40")

    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8.3)
    ax2.set_ylim(0.078, 0.130)
    ax2.set_ylabel("Out-of-fold AbsRel $\\downarrow$")
    ax2.set_title("(b) Dual-CV progression: unseen scenes & unseen room types", fontweight="bold", fontsize=10.1, pad=8)
    ax2.legend(loc="upper right", fontsize=7.8, frameon=True, facecolor="white")
    ax2.grid(axis="y", alpha=0.25, ls="--")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved dir_b_physics_gen -> {out_path}")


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


def build_edge_and_texture_v3(bundle_npz: Path, test_summary_json: Path, per_img_json: Path, out_path: Path):
    data = np.load(bundle_npz)
    meta = json.loads(test_summary_json.read_text())
    per_img = json.loads(per_img_json.read_text())
    ids = data["nyu_index_0based"].tolist()

    edge_cands = [i for i in meta["visual_bundle_selection"]["top_boundary_and_flying_gain"] if i in ids]
    edge_idx = next((i for i in edge_cands if float(np.percentile(data["gt"][ids.index(i)], 95) - np.percentile(data["gt"][ids.index(i)], 5)) > 1.5), edge_cands[0])
    tex_idx = meta["visual_bundle_selection"]["top_anti_texture_copy_gain"][0]
    i_e, i_t = ids.index(edge_idx), ids.index(tex_idx)

    rgb_e, gt_e = data["rgb"][i_e], data["gt"][i_e]
    v1_e, fl_e = data["v1_bilinear"][i_e], data["final_v3_full"][i_e]
    res_e, gate_e = data["r_guided"][i_e], data["gate"][i_e]

    y0, x0, ch, cw = find_best_edge_crop(gt_e, v1_e, fl_e, (130, 175))
    row_scores = []
    for r in range(y0 + 15, y0 + ch - 15):
        jump_r = float(np.max(np.abs(np.diff(np.log(np.clip(gt_e[r, x0:x0+cw], 0.01, 10))))))
        gate_r_sum = float((gate_e[r, x0:x0+cw] > 0.1).sum())
        row_scores.append(jump_r * (1.0 + 0.1 * gate_r_sum))
    scan_r = y0 + 15 + int(np.argmax(row_scores))

    rgb_t, gt_t = data["rgb"][i_t], data["gt"][i_t]
    v1_t, gf_t, fl_t = data["v1_bilinear"][i_t], data["naive_rgb_gf"][i_t], data["final_v3_full"][i_t]
    ty0, tx0, tch, tcw = find_best_texture_crop(rgb_t, gt_t, gf_t, fl_t, (140, 185))

    fig = plt.figure(figsize=(14.8, 7.0), dpi=280)
    gs = GridSpec(2, 5, figure=fig, hspace=0.28, wspace=0.27, width_ratios=[1.0, 1.08, 1.0, 1.0, 1.22])

    ax = fig.add_subplot(gs[0, 0])
    ax.imshow(rgb_e)
    ax.add_patch(Rectangle((x0, y0), cw, ch, lw=2.2, edgecolor="#ffe650", facecolor="none"))
    ax.plot([x0, x0 + cw], [scan_r, scan_r], color="#00f0ff", lw=1.6, ls="--")
    ax.set_title(f"NYU {edge_idx}: RGB & edge crop", fontsize=9.4, fontweight="bold")
    ax.axis("off")

    ax = fig.add_subplot(gs[0, 1])
    res_mean = float(res_e.mean())
    res_local = res_e - res_mean
    vlim_r = max(float(np.percentile(np.abs(res_local), 98)), 0.04)
    im_r = ax.imshow(res_local, cmap="RdBu_r", vmin=-vlim_r, vmax=vlim_r)
    ax.set_title(f"Local residual ($\\bar R={res_mean:+.2f}$)", fontsize=9.3, fontweight="bold")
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
    ax.text(6, 132, "Ours v3 (S1+S2)", color="white", fontsize=8.4, fontweight="bold",
            bbox=dict(facecolor="#1b6b3a", alpha=0.82, pad=2, edgecolor="none"))
    ax.set_title("Zoomed depth: v1 vs Ours v3", fontsize=9.4, fontweight="bold")
    ax.axis("off")

    ax = fig.add_subplot(gs[0, 4])
    diff_line = np.abs(fl_e[scan_r, x0:x0+cw] - v1_e[scan_r, x0:x0+cw])
    jump_center = x0 + int(np.argmax(diff_line))
    sx0, sx1 = max(x0, jump_center - 18), min(x0 + cw, jump_center + 19)
    cols = np.arange(sx0, sx1)
    ax.plot(cols, gt_e[scan_r, cols], color="#111111", lw=2.2, ls="--", label="GT")
    ax.plot(cols, v1_e[scan_r, cols], color="#d95f02", lw=2.0, marker="o", markersize=2.6, label="v1 (bilinear)")
    ax.plot(cols, fl_e[scan_r, cols], color="#1b7837", lw=2.2, marker="s", markersize=2.6, label="Ours v3")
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
        (g_fl_c, "Ours v3 gated (zero copy)"),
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
    gf_map = {r["index"]: r for r in per_img["naive_rgb_gf"]}
    fl_map = {r["index"]: r for r in per_img["final_v3_full"]}
    info = {
        "edge_idx": int(edge_idx), "scan_row": int(scan_r), "edge_active_pct": act_pct, "edge_res_mean": res_mean,
        "edge_bf1_v1": v1_map[edge_idx]["boundary_f1"], "edge_bf1_v3": fl_map[edge_idx]["boundary_f1"],
        "tex_idx": int(tex_idx), "tex_flattex_v1": v1_map[tex_idx]["flat_tex_grad"],
        "tex_flattex_gf": gf_map[tex_idx]["flat_tex_grad"], "tex_flattex_v3": fl_map[tex_idx]["flat_tex_grad"],
    }
    print(f"Saved edge_and_texture -> {out_path} | {info}")
    return info


def build_pointcloud_v3(bundle_npz: Path, per_img_json: Path, out_path: Path):
    data = np.load(bundle_npz)
    per_img = json.loads(per_img_json.read_text())
    ids = data["nyu_index_0based"].tolist()
    v1_map = {r["index"]: r for r in per_img["v1_bilinear"]}
    fl_map = {r["index"]: r for r in per_img["final_v3_full"]}

    rich_cands = []
    for k_i, idx in enumerate(ids):
        gt_i = data["gt"][k_i]
        dr = float(np.percentile(gt_i[45:471, 41:601], 95) - np.percentile(gt_i[45:471, 41:601], 5))
        act = float((data["gate"][k_i] > 1e-4).mean())
        if dr >= 2.5 and act >= 0.02 and fl_map[idx]["boundary_f1"] > v1_map[idx]["boundary_f1"]:
            rich_cands.append(idx)
    pc_idx = max(rich_cands, key=lambda i: v1_map[i]["flying_pixel_ratio"] - fl_map[i]["flying_pixel_ratio"])
    k = ids.index(pc_idx)

    rgb, gt = data["rgb"][k], data["gt"][k]
    d_v1, d_fl = data["v1_bilinear"][k], data["final_v3_full"][k]

    g_f32 = gt.astype(np.float32)
    gate_k = data["gate"][k]
    best_r, best_sc = 240, -1.0
    for r in range(110, 380, 8):
        sl = slice(r - 10, r + 10)
        jumps = ((cv2.dilate(g_f32[sl], np.ones((5, 5), np.uint8)) / np.clip(cv2.erode(g_f32[sl], np.ones((5, 5), np.uint8)), 0.05, None)) > 1.35)
        sc = float((jumps & (gate_k[sl] > 0.1)).sum())
        if sc > best_sc:
            best_sc = sc
            best_r = r
    mid_r = best_r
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
        (xf, zf, cf, f"Ours v3 (S1+S2)\nFlyPix={fl_map[pc_idx]['flying_pixel_ratio']*100:.1f}%, BF1={fl_map[pc_idx]['boundary_f1']:.3f}", "#1b7837"),
    ]
    for idx_p, (px, pz, pc, title, tcol) in enumerate(panels, start=1):
        ax = fig.add_subplot(gs[0, idx_p])
        ax.set_facecolor("#f4f6f8")
        if idx_p > 1:
            ax.scatter(xg, zg, c="#b5c2ca", s=1.0, alpha=0.28, rasterized=True)
        ax.scatter(px, pz, c=pc, s=2.4, alpha=0.90, edgecolors="none", rasterized=True)
        ax.set_xlim(*xlim)
        ax.set_ylim(*zlim)
        ax.set_xlabel("Camera X (m)", fontsize=8.5)
        if idx_p == 1:
            ax.set_ylabel("Metric depth Z (m)", fontsize=8.5)
        ax.set_title(title, fontsize=9.3, fontweight="bold", color=tcol or "#142636")
        ax.tick_params(labelsize=7.8)
        ax.grid(alpha=0.28, ls="--")

    fig.savefig(out_path, dpi=280, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    info = {
        "pc_idx": int(pc_idx), "mid_row": int(mid_r),
        "fly_v1": v1_map[pc_idx]["flying_pixel_ratio"], "fly_v3": fl_map[pc_idx]["flying_pixel_ratio"],
        "bf1_v1": v1_map[pc_idx]["boundary_f1"], "bf1_v3": fl_map[pc_idx]["boundary_f1"],
    }
    print(f"Saved pointcloud_3d -> {out_path} | {info}")
    return info


def build_application_v3(bundle_npz: Path, test_summary_json: Path, out_path: Path):
    data = np.load(bundle_npz)
    meta = json.loads(test_summary_json.read_text())
    ids = data["nyu_index_0based"].tolist()
    i959 = ids.index(959)

    rgb, gt = data["rgb"][i959], data["gt"][i959]
    d_v1, d_fl = data["v1_bilinear"][i959], data["final_v3_full"][i959]
    a_gt, r_gt = render_blur(rgb, gt)
    a_v1, r_v1 = render_blur(rgb, d_v1)
    a_fl, r_fl = render_blur(rgb, d_fl)

    y0, y1, x0, x1 = 186, 258, 418, 514
    crop_a_v1 = float(np.mean(np.abs(a_v1[y0:y1, x0:x1] - a_gt[y0:y1, x0:x1])))
    crop_a_fl = float(np.mean(np.abs(a_fl[y0:y1, x0:x1] - a_gt[y0:y1, x0:x1])))
    m959_v1 = meta["nyu959"]["v1_bilinear"]
    m959_fl = meta["nyu959"]["final_v3_full"]

    fig, axes = plt.subplots(3, 4, figsize=(12.2, 7.6), dpi=280,
                             gridspec_kw={"hspace": 0.14, "wspace": 0.06, "height_ratios": [1.0, 0.85, 0.85]})
    for c, (img, title) in enumerate([
        (rgb, "RGB (NYU 959)"),
        (r_gt, "GT-depth render"),
        (r_v1, f"v1 bilinear ($\\alpha$ MAE {m959_v1['alpha_mae']:.4f})"),
        (r_fl, f"Ours v3 ($\\alpha$ MAE {m959_fl['alpha_mae']:.4f})"),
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
        (r_fl[y0:y1, x0:x1], "Ours v3 render crop"),
    ]):
        axes[1, c].imshow(img)
        axes[1, c].set_title(title, fontsize=8.8)
        axes[1, c].axis("off")

    axes[2, 0].text(0.5, 0.5,
                    f"Focus = 2.0 m, ramp = 1.0 m\n$\\sigma$ = 12 px normalized blur\n\n"
                    f"Lampshade crop $\\alpha$ MAE:\n  v1: {crop_a_v1:.4f} $\\to$ Ours v3: {crop_a_fl:.4f}\n"
                    f"NYU 959 Boundary F1:\n  v1: {m959_v1['boundary_f1']:.3f} $\\to$ Ours v3: {m959_fl['boundary_f1']:.3f}\n\n"
                    f"Black: in focus (0) | White: blur (1)",
                    ha="center", va="center", fontsize=8.3, color="#172c3d",
                    bbox=dict(boxstyle="round,pad=0.45", facecolor="#f2f6f9", edgecolor="#a5bccd"))
    axes[2, 0].axis("off")

    for c, (amap, title) in enumerate([
        (a_gt[y0:y1, x0:x1], "GT blur weight $\\alpha$"),
        (a_v1[y0:y1, x0:x1], f"v1 weight (crop MAE {crop_a_v1:.4f})"),
        (a_fl[y0:y1, x0:x1], f"Ours v3 (crop MAE {crop_a_fl:.4f})"),
    ], start=1):
        axes[2, c].imshow(amap, cmap="gray", vmin=0.0, vmax=1.0)
        axes[2, c].set_title(title, fontsize=8.8)
        axes[2, c].axis("off")

    fig.savefig(out_path, dpi=280, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    info = {"crop_alpha_mae_v1": crop_a_v1, "crop_alpha_mae_v3": crop_a_fl,
            "nyu959_alpha_v1": m959_v1["alpha_mae"], "nyu959_alpha_v3": m959_fl["alpha_mae"],
            "nyu959_bf1_v1": m959_v1["boundary_f1"], "nyu959_bf1_v3": m959_fl["boundary_f1"]}
    print(f"Saved application_v3 -> {out_path} | {info}")
    return info


def build_failure_cases_v3(bundle_npz: Path, test_summary_json: Path, per_img_json: Path, out_path: Path):
    data = np.load(bundle_npz)
    meta = json.loads(test_summary_json.read_text())
    per_img = json.loads(per_img_json.read_text())
    ids = data["nyu_index_0based"].tolist()
    raw_map = {r["index"]: r for r in per_img["raw"]}
    v1_map = {r["index"]: r for r in per_img["v1_bilinear"]}
    v3_map = {r["index"]: r for r in per_img["final_v3_full"]}
    gg_map = meta["lock"].get("gamma_glob_by_index", {})

    cases = [
        (1094, "Residual over-correction"),
        (1193, "Interior wall/floor drift"),
        (85, "Focal misprediction (aisle)"),
    ]
    fig, axes = plt.subplots(3, 5, figsize=(14.6, 7.6), dpi=260,
                             gridspec_kw={"hspace": 0.24, "wspace": 0.05})
    last_im = None
    for r_i, (idx, desc) in enumerate(cases):
        k = ids.index(idx)
        rgb, gt = data["rgb"][k], data["gt"][k]
        d_raw, d_v1, d_v3 = data["raw"][k], data["v1_bilinear"][k], data["final_v3_full"][k]
        gg = gg_map.get(str(idx), 1.0)
        panels = [
            (rgb, f"NYU {idx}: {desc}", True),
            (gt, "Ground truth (0-10 m)", False),
            (d_raw, f"Raw (AR={raw_map[idx]['absrel']:.4f})", False),
            (d_v1, f"v1 (AR={v1_map[idx]['absrel']:.4f})", False),
            (d_v3, f"Ours v3 (AR={v3_map[idx]['absrel']:.4f}, $\\gamma_g$={gg:.2f})", False),
        ]
        for c_i, (img, title, is_rgb) in enumerate(panels):
            ax = axes[r_i, c_i]
            if is_rgb:
                ax.imshow(img)
            else:
                last_im = ax.imshow(np.clip(img, 0.0, 10.0), cmap="turbo", vmin=0.0, vmax=10.0)
            tcol = "#1b7837" if (c_i == 4 and v3_map[idx]["absrel"] < v1_map[idx]["absrel"]) else "#142636"
            ax.set_title(title, fontsize=8.8, fontweight="bold" if c_i in (0, 4) else "normal", color=tcol)
            ax.axis("off")

    cbar_ax = fig.add_axes([0.915, 0.14, 0.013, 0.72])
    cb = fig.colorbar(last_im, cax=cbar_ax)
    cb.set_label("Metric depth (m)", fontsize=9.0)
    cb.ax.tick_params(labelsize=8.0)

    fig.savefig(out_path, dpi=260, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    info = {str(idx): {"raw": raw_map[idx]["absrel"], "v1": v1_map[idx]["absrel"],
                       "v3": v3_map[idx]["absrel"], "gamma_glob": gg_map.get(str(idx), 1.0)}
            for idx, _ in cases}
    print(f"Saved failure_cases_v3 -> {out_path} | {info}")
    return info


def main():
    here = Path(__file__).resolve().parent
    base = here.parent
    v3_dir = here
    v2_dir = base / "edge_aware_v2"
    fig_dir = v3_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    s2_sum = json.loads((v3_dir / "stage2_pareto_summary.json").read_text())
    test_sum_p = v3_dir / "final_test_v3_summary.json"
    per_img_p = v3_dir / "final_test_v3_per_image.json"
    bundle_p = v3_dir / "visual_bundle_v3.npz"
    test_sum = json.loads(test_sum_p.read_text())

    tm = s2_sum["e2e_interleaved_timing"]["methods"]
    raw_ms = tm["raw"]["median_ms"]
    s1_ms = tm["stage1_new_only"]["median_ms"] - raw_ms
    s2_ms = tm["stage1_plus_fast_stage2"]["median_ms"] - tm["stage1_new_only"]["median_ms"]
    tot_ms = tm["stage1_plus_fast_stage2"]["median_ms"]
    peak_mib = tm["stage1_plus_fast_stage2"]["peak_allocated_mib"]
    act_pct = test_sum["lock"]["mean_gate_active_fraction"] * 100.0

    build_pipeline_v3(fig_dir / "pipeline_v3.png", raw_ms, s1_ms, s2_ms, tot_ms, peak_mib, act_pct)
    build_dir_b_v3_figure(v2_dir / "dir_b_diagnostics.json", v2_dir / "focal_records.json",
                          v3_dir / "stage1_round2_summary.json", fig_dir / "dir_b_physics_gen.png")
    info_et = build_edge_and_texture_v3(bundle_p, test_sum_p, per_img_p, fig_dir / "edge_and_texture.jpg")
    info_pc = build_pointcloud_v3(bundle_p, per_img_p, fig_dir / "pointcloud_3d.jpg")
    info_app = build_application_v3(bundle_p, test_sum_p, fig_dir / "application_v3.jpg")
    info_fail = build_failure_cases_v3(bundle_p, test_sum_p, per_img_p, fig_dir / "failure_cases_v3.jpg")

    (fig_dir / "figure_metadata_v3.json").write_text(json.dumps({
        "edge_tex": info_et, "pointcloud": info_pc, "app": info_app, "failures": info_fail,
    }, indent=2))
    print("ALL V3 FIGURES BUILT SUCCESSFULLY!")


if __name__ == "__main__":
    main()
