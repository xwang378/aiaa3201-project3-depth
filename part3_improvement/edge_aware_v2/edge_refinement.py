"""Direction C: Anti-texture-copy edge-aware metric depth refinement & boundary metrics.

All refinement operators operate strictly on RGB + single-pass UniDepthV2 outputs
(D_cam, R_coarse / D_v1) with zero test-time ground truth access.
"""
import math
import numpy as np
import cv2
import torch
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# 1. Evaluation Metrics (Course Protocol + Boundary F1 + Texture-Copy + Blur)
# ---------------------------------------------------------------------------

def valid_crop_mask(gt: np.ndarray) -> np.ndarray:
    mask = np.zeros((480, 640), dtype=bool)
    mask[45:471, 41:601] = True
    mask &= np.isfinite(gt) & (gt > 0.001) & (gt < 10.0)
    return mask


def course_metrics(pred: np.ndarray, gt: np.ndarray, mask: np.ndarray | None = None):
    if mask is None:
        mask = valid_crop_mask(gt)
    p = np.clip(pred[mask].astype(np.float64), 0.001, 10.0)
    g = gt[mask].astype(np.float64)
    absrel = float(np.mean(np.abs(p - g) / g))
    rmse_m = float(np.sqrt(np.mean((p - g) ** 2)))
    delta1 = float(np.mean(np.maximum(p / g, g / p) < 1.25))
    return {"absrel": absrel, "rmse_m": rmse_m, "delta1": delta1}


def _max_neighbor_ratio(depth: np.ndarray) -> np.ndarray:
    """For each pixel p, max_{q in 8-neighborhood(p)} (D(q) / D(p)) using 3x3 dilation."""
    d = np.clip(depth.astype(np.float32), 1e-4, 10.0)
    kernel = np.ones((3, 3), dtype=np.uint8)
    d_max = cv2.dilate(d, kernel, borderType=cv2.BORDER_REPLICATE)
    return d_max / d


def boundary_f1_depthpro(pred: np.ndarray, gt: np.ndarray, mask: np.ndarray | None = None,
                         tol_px: int = 1, thresholds=None):
    """Multi-threshold occluding-contour Boundary F1 (Depth Pro [7] style).

    Evaluates foreground-side occluding contours where max_{q in N_8(p)} D(q)/D(p) > t
    across t in linspace(1.05, 1.25, 10) inside the valid crop mask, allowing a
    symmetric spatial tolerance of tol_px (default 1 px for Kinect RGB-D alignment).
    """
    if mask is None:
        mask = valid_crop_mask(gt)
    if thresholds is None:
        thresholds = np.linspace(1.05, 1.25, 10)

    # Restrict strictly to interior of valid crop so border dilation never leaks
    inner = cv2.erode(mask.astype(np.uint8), np.ones((3, 3), dtype=np.uint8)) > 0
    r_gt = _max_neighbor_ratio(gt)
    r_pr = _max_neighbor_ratio(np.clip(pred, 0.001, 10.0))

    if tol_px > 0:
        tol_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * tol_px + 1, 2 * tol_px + 1))
    else:
        tol_k = None

    f1s, precs, recs = [], [], []
    for t in thresholds:
        e_gt = (r_gt > t) & inner
        e_pr = (r_pr > t) & inner
        n_gt = int(e_gt.sum())
        n_pr = int(e_pr.sum())
        if n_gt == 0 and n_pr == 0:
            continue
        if n_gt == 0 or n_pr == 0:
            f1s.append(0.0)
            precs.append(0.0)
            recs.append(0.0)
            continue
        if tol_k is not None:
            e_gt_d = cv2.dilate(e_gt.astype(np.uint8), tol_k) > 0
            e_pr_d = cv2.dilate(e_pr.astype(np.uint8), tol_k) > 0
            tp_p = int((e_pr & e_gt_d).sum())
            tp_r = int((e_gt & e_pr_d).sum())
        else:
            tp_p = tp_r = int((e_pr & e_gt).sum())
        prec = tp_p / n_pr
        rec = tp_r / n_gt
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        precs.append(prec)
        recs.append(rec)
        f1s.append(f1)

    if not f1s:
        return {"boundary_f1": 1.0, "boundary_prec": 1.0, "boundary_rec": 1.0}
    return {
        "boundary_f1": float(np.mean(f1s)),
        "boundary_prec": float(np.mean(precs)),
        "boundary_rec": float(np.mean(recs)),
    }


def boundary_and_flying_metrics(pred: np.ndarray, gt: np.ndarray, rgb_u8: np.ndarray,
                                mask: np.ndarray | None = None):
    """Comprehensive boundary, 3D flying-pixel, gradient, and anti-texture-copy metrics."""
    if mask is None:
        mask = valid_crop_mask(gt)
    inner = cv2.erode(mask.astype(np.uint8), np.ones((5, 5), dtype=np.uint8)) > 0
    pr = np.clip(pred.astype(np.float64), 0.001, 10.0)
    g = gt.astype(np.float64)

    # 1. Depth Pro multi-threshold Boundary F1 (1-px tolerance and exact 0-px)
    bf1_1 = boundary_f1_depthpro(pr, g, mask, tol_px=1)
    bf1_0 = boundary_f1_depthpro(pr, g, mask, tol_px=0)

    # 2. Boundary-Band AbsRel & RMSE (within +-4 px of GT occluding contour at t=1.10)
    r_gt = _max_neighbor_ratio(g)
    gt_edge = (r_gt > 1.10) & inner
    band_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))  # r=4 px
    edge_band = (cv2.dilate(gt_edge.astype(np.uint8), band_k) > 0) & inner
    if edge_band.sum() > 0:
        band_absrel = float(np.mean(np.abs(pr[edge_band] - g[edge_band]) / g[edge_band]))
        band_rmse = float(np.sqrt(np.mean((pr[edge_band] - g[edge_band]) ** 2)))
    else:
        band_absrel = float(np.mean(np.abs(pr[inner] - g[inner]) / g[inner]))
        band_rmse = float(np.sqrt(np.mean((pr[inner] - g[inner]) ** 2)))

    # 3. 3D Flying-Pixel Ratio in boundary band:
    # A pixel in the discontinuity band is a "flying pixel" if its predicted depth sits
    # strictly in empty mid-air between local GT foreground and background (10% interior
    # margin) AND differs from its own true GT surface by > 8%.
    g_f32 = g.astype(np.float32)
    win_k = np.ones((7, 7), dtype=np.uint8)
    g_min = cv2.erode(g_f32, win_k, borderType=cv2.BORDER_REPLICATE).astype(np.float64)
    g_max = cv2.dilate(g_f32, win_k, borderType=cv2.BORDER_REPLICATE).astype(np.float64)
    strong_jump = (g_max / np.clip(g_min, 1e-4, None) > 1.25) & edge_band
    if strong_jump.sum() > 0:
        gap = g_max - g_min
        in_midair = (pr > g_min + 0.15 * gap) & (pr < g_max - 0.15 * gap)
        off_gt = (np.abs(pr - g) / g) > 0.08
        flying_ratio = float(np.mean(in_midair[strong_jump] & off_gt[strong_jump]))
    else:
        flying_ratio = 0.0

    # 4. Log-depth Gradient MAE on valid interior
    log_pr = np.log(pr)
    log_gt = np.log(np.clip(g, 1e-4, 10.0))
    gx_p = np.abs(log_pr[:, 1:] - log_pr[:, :-1])
    gy_p = np.abs(log_pr[1:, :] - log_pr[:-1, :])
    gx_g = np.abs(log_gt[:, 1:] - log_gt[:, :-1])
    gy_g = np.abs(log_gt[1:, :] - log_gt[:-1, :])
    mx = inner[:, 1:] & inner[:, :-1]
    my = inner[1:, :] & inner[:-1, :]
    grad_mae = float(0.5 * (np.mean(np.abs(gx_p[mx] - gx_g[mx])) + np.mean(np.abs(gy_p[my] - gy_g[my]))))

    # 5. Anti-Texture-Copy Metric (Handout 5.3 C: "without copying texture into depth")
    # Identify flat-GT, high-RGB-texture pixels:
    # - GT depth is flat in 5x5 window: max/min < 1.03
    # - RGB Sobel magnitude is in top 20% of the valid crop
    gray = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    rgx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    rgy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    rgb_grad = np.hypot(rgx, rgy)
    rgb_thr = float(np.percentile(rgb_grad[inner], 80.0))
    flat_k = np.ones((5, 5), dtype=np.uint8)
    g5_min = cv2.erode(g_f32, flat_k, borderType=cv2.BORDER_REPLICATE)
    g5_max = cv2.dilate(g_f32, flat_k, borderType=cv2.BORDER_REPLICATE)
    flat_textured = (g5_max / np.clip(g5_min, 1e-4, None) < 1.03) & (rgb_grad >= rgb_thr) & inner

    pr_gx = cv2.Sobel(log_pr.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3) / 8.0
    pr_gy = cv2.Sobel(log_pr.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3) / 8.0
    pr_gmag = np.hypot(pr_gx, pr_gy)
    gt_gx = cv2.Sobel(log_gt.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3) / 8.0
    gt_gy = cv2.Sobel(log_gt.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3) / 8.0
    gt_gmag = np.hypot(gt_gx, gt_gy)

    if flat_textured.sum() > 0:
        tex_copy_grad = float(np.mean(pr_gmag[flat_textured]))
        tex_copy_excess = float(np.mean(np.abs(pr_gmag[flat_textured] - gt_gmag[flat_textured])))
    else:
        tex_copy_grad = 0.0
        tex_copy_excess = 0.0

    return {
        "boundary_f1": bf1_1["boundary_f1"],
        "boundary_prec": bf1_1["boundary_prec"],
        "boundary_rec": bf1_1["boundary_rec"],
        "boundary_f1_exact0": bf1_0["boundary_f1"],
        "band_absrel": band_absrel,
        "band_rmse_m": band_rmse,
        "flying_pixel_ratio": flying_ratio,
        "log_grad_mae": grad_mae,
        "flat_tex_grad": tex_copy_grad,
        "flat_tex_excess": tex_copy_excess,
    }


def background_blur_metrics(pred: np.ndarray, gt: np.ndarray, rgb_u8: np.ndarray,
                            mask: np.ndarray | None = None):
    """Exact course-report background-normalized Gaussian blur evaluation (focus=2m, ramp=1m, sigma=12px)."""
    if mask is None:
        mask = valid_crop_mask(gt)
    img = rgb_u8.astype(np.float32) / 255.0

    def render(d):
        alpha = np.clip(d.astype(np.float32) - 2.0, 0.0, 1.0)
        num = cv2.GaussianBlur(img * alpha[..., None], (0, 0), 12.0, borderType=cv2.BORDER_REFLECT)
        den = cv2.GaussianBlur(alpha, (0, 0), 12.0, borderType=cv2.BORDER_REFLECT)
        bg = num / np.maximum(den[..., None], 1e-6)
        out = (1.0 - alpha[..., None]) * img + alpha[..., None] * bg
        return alpha, out

    a_gt, r_gt = render(gt)
    a_pr, r_pr = render(np.clip(pred, 0.001, 10.0))
    alpha_mae = float(np.mean(np.abs(a_pr[mask] - a_gt[mask])))
    render_mae = float(np.mean(np.abs(r_pr[mask] - r_gt[mask])))
    trans = mask & (gt > 2.0) & (gt < 3.0)
    trans_alpha_mae = float(np.mean(np.abs(a_pr[trans] - a_gt[trans]))) if trans.sum() > 0 else alpha_mae
    return {
        "alpha_mae": alpha_mae,
        "render_mae": render_mae,
        "trans_alpha_mae": trans_alpha_mae,
    }


class GTContext:
    """Precomputed GT & RGB masks for fast, consistent multi-variant evaluation on one image."""

    def __init__(self, gt: np.ndarray, rgb_u8: np.ndarray):
        self.gt = gt.astype(np.float64)
        self.rgb_u8 = rgb_u8
        self.mask = valid_crop_mask(gt)
        self.inner = cv2.erode(self.mask.astype(np.uint8), np.ones((5, 5), dtype=np.uint8)) > 0
        self.inner_bf1 = cv2.erode(self.mask.astype(np.uint8), np.ones((3, 3), dtype=np.uint8)) > 0
        self.thresholds = np.linspace(1.05, 1.25, 10)
        self.tol_k1 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))

        # Precompute GT occluding contours for all 10 thresholds
        self.r_gt = _max_neighbor_ratio(self.gt)
        self.e_gt_list = []
        self.e_gt_d1_list = []
        for t in self.thresholds:
            e = (self.r_gt > t) & self.inner_bf1
            self.e_gt_list.append(e)
            self.e_gt_d1_list.append(cv2.dilate(e.astype(np.uint8), self.tol_k1) > 0)

        # Boundary band (+-4 px around t=1.10 GT contour)
        gt_edge = (self.r_gt > 1.10) & self.inner
        band_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        self.edge_band = (cv2.dilate(gt_edge.astype(np.uint8), band_k) > 0) & self.inner

        # Strong jump mask for 3D flying-pixel ratio
        g_f32 = self.gt.astype(np.float32)
        win_k = np.ones((7, 7), dtype=np.uint8)
        self.g_min = cv2.erode(g_f32, win_k, borderType=cv2.BORDER_REPLICATE).astype(np.float64)
        self.g_max = cv2.dilate(g_f32, win_k, borderType=cv2.BORDER_REPLICATE).astype(np.float64)
        self.strong_jump = (self.g_max / np.clip(self.g_min, 1e-4, None) > 1.25) & self.edge_band
        self.gap = self.g_max - self.g_min

        # Log-depth gradients of GT
        self.log_gt = np.log(np.clip(self.gt, 1e-4, 10.0))
        self.gx_g = np.abs(self.log_gt[:, 1:] - self.log_gt[:, :-1])
        self.gy_g = np.abs(self.log_gt[1:, :] - self.log_gt[:-1, :])
        self.mx = self.inner[:, 1:] & self.inner[:, :-1]
        self.my = self.inner[1:, :] & self.inner[:-1, :]

        # Flat-GT, high-RGB-texture mask (Anti-Texture-Copy domain)
        gray = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
        rgx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        rgy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        rgb_grad = np.hypot(rgx, rgy)
        rgb_thr = float(np.percentile(rgb_grad[self.inner], 80.0))
        flat_k = np.ones((5, 5), dtype=np.uint8)
        g5_min = cv2.erode(g_f32, flat_k, borderType=cv2.BORDER_REPLICATE)
        g5_max = cv2.dilate(g_f32, flat_k, borderType=cv2.BORDER_REPLICATE)
        self.flat_textured = (g5_max / np.clip(g5_min, 1e-4, None) < 1.03) & (rgb_grad >= rgb_thr) & self.inner

        gt_gx = cv2.Sobel(self.log_gt.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3) / 8.0
        gt_gy = cv2.Sobel(self.log_gt.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3) / 8.0
        self.gt_gmag = np.hypot(gt_gx, gt_gy)

        # Precompute GT background blur reference
        self.img_f32 = rgb_u8.astype(np.float32) / 255.0
        self.a_gt, self.r_gt_blur = self._render_blur(self.gt)
        self.trans_mask = self.mask & (self.gt > 2.0) & (self.gt < 3.0)

    def _render_blur(self, d: np.ndarray):
        alpha = np.clip(d.astype(np.float32) - 2.0, 0.0, 1.0)
        num = cv2.GaussianBlur(self.img_f32 * alpha[..., None], (0, 0), 12.0, borderType=cv2.BORDER_REFLECT)
        den = cv2.GaussianBlur(alpha, (0, 0), 12.0, borderType=cv2.BORDER_REFLECT)
        bg = num / np.maximum(den[..., None], 1e-6)
        out = (1.0 - alpha[..., None]) * self.img_f32 + alpha[..., None] * bg
        return alpha, out

    def evaluate(self, pred: np.ndarray) -> dict:
        pr = np.clip(pred.astype(np.float64), 0.001, 10.0)
        g = self.gt
        p_v = pr[self.mask]
        g_v = g[self.mask]
        absrel = float(np.mean(np.abs(p_v - g_v) / g_v))
        rmse_m = float(np.sqrt(np.mean((p_v - g_v) ** 2)))
        delta1 = float(np.mean(np.maximum(p_v / g_v, g_v / p_v) < 1.25))

        # Boundary F1 (tol=1 and tol=0)
        r_pr = _max_neighbor_ratio(pr)
        f1s_1, precs_1, recs_1, f1s_0 = [], [], [], []
        for idx_t, t in enumerate(self.thresholds):
            e_gt = self.e_gt_list[idx_t]
            e_pr = (r_pr > t) & self.inner_bf1
            n_gt = int(e_gt.sum())
            n_pr = int(e_pr.sum())
            if n_gt == 0 and n_pr == 0:
                continue
            if n_gt == 0 or n_pr == 0:
                f1s_1.append(0.0); precs_1.append(0.0); recs_1.append(0.0); f1s_0.append(0.0)
                continue
            e_gt_d = self.e_gt_d1_list[idx_t]
            e_pr_d = cv2.dilate(e_pr.astype(np.uint8), self.tol_k1) > 0
            p1 = int((e_pr & e_gt_d).sum()) / n_pr
            r1 = int((e_gt & e_pr_d).sum()) / n_gt
            f1s_1.append((2.0 * p1 * r1 / (p1 + r1)) if (p1 + r1) > 0 else 0.0)
            precs_1.append(p1)
            recs_1.append(r1)
            tp0 = int((e_pr & e_gt).sum())
            p0 = tp0 / n_pr
            r0 = tp0 / n_gt
            f1s_0.append((2.0 * p0 * r0 / (p0 + r0)) if (p0 + r0) > 0 else 0.0)

        bf1_1 = float(np.mean(f1s_1)) if f1s_1 else 1.0
        bprec_1 = float(np.mean(precs_1)) if precs_1 else 1.0
        brec_1 = float(np.mean(recs_1)) if recs_1 else 1.0
        bf1_0 = float(np.mean(f1s_0)) if f1s_0 else 1.0

        # Boundary-band accuracy
        if self.edge_band.sum() > 0:
            band_absrel = float(np.mean(np.abs(pr[self.edge_band] - g[self.edge_band]) / g[self.edge_band]))
            band_rmse = float(np.sqrt(np.mean((pr[self.edge_band] - g[self.edge_band]) ** 2)))
        else:
            band_absrel, band_rmse = absrel, rmse_m

        # 3D Flying-pixel ratio
        if self.strong_jump.sum() > 0:
            in_mid = (pr > self.g_min + 0.15 * self.gap) & (pr < self.g_max - 0.15 * self.gap)
            off_gt = (np.abs(pr - g) / g) > 0.08
            flying_ratio = float(np.mean(in_mid[self.strong_jump] & off_gt[self.strong_jump]))
        else:
            flying_ratio = 0.0

        # Log-depth gradient MAE
        log_pr = np.log(pr)
        gx_p = np.abs(log_pr[:, 1:] - log_pr[:, :-1])
        gy_p = np.abs(log_pr[1:, :] - log_pr[:-1, :])
        grad_mae = float(0.5 * (np.mean(np.abs(gx_p[self.mx] - self.gx_g[self.mx])) +
                                np.mean(np.abs(gy_p[self.my] - self.gy_g[self.my]))))

        # Anti-texture-copy metric
        pr_gx = cv2.Sobel(log_pr.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3) / 8.0
        pr_gy = cv2.Sobel(log_pr.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3) / 8.0
        pr_gmag = np.hypot(pr_gx, pr_gy)
        if self.flat_textured.sum() > 0:
            tex_copy_grad = float(np.mean(pr_gmag[self.flat_textured]))
            tex_copy_excess = float(np.mean(np.abs(pr_gmag[self.flat_textured] - self.gt_gmag[self.flat_textured])))
        else:
            tex_copy_grad, tex_copy_excess = 0.0, 0.0

        # Background blur proxy
        a_pr, r_pr = self._render_blur(pr)
        alpha_mae = float(np.mean(np.abs(a_pr[self.mask] - self.a_gt[self.mask])))
        render_mae = float(np.mean(np.abs(r_pr[self.mask] - self.r_gt_blur[self.mask])))
        trans_alpha_mae = (float(np.mean(np.abs(a_pr[self.trans_mask] - self.a_gt[self.trans_mask])))
                           if self.trans_mask.sum() > 0 else alpha_mae)

        return {
            "absrel": absrel,
            "rmse_m": rmse_m,
            "delta1": delta1,
            "boundary_f1": bf1_1,
            "boundary_prec": bprec_1,
            "boundary_rec": brec_1,
            "boundary_f1_exact0": bf1_0,
            "band_absrel": band_absrel,
            "band_rmse_m": band_rmse,
            "flying_pixel_ratio": flying_ratio,
            "log_grad_mae": grad_mae,
            "flat_tex_grad": tex_copy_grad,
            "flat_tex_excess": tex_copy_excess,
            "alpha_mae": alpha_mae,
            "render_mae": render_mae,
            "trans_alpha_mae": trans_alpha_mae,
        }


# ---------------------------------------------------------------------------
# 2. Edge-Aware Refinement Operators (Vectorized PyTorch, GPU or CPU)
# ---------------------------------------------------------------------------

def _box_mean(x: torch.Tensor, r: int) -> torch.Tensor:
    """Fast box filter with replicate padding; x shape (B, C, H, W)."""
    k = 2 * r + 1
    return F.avg_pool2d(F.pad(x, (r, r, r, r), mode="replicate"), kernel_size=k, stride=1)


def fast_guided_filter(guide: torch.Tensor, src: torch.Tensor, r: int = 8, eps: float = 1e-3,
                       subsample: int = 1) -> torch.Tensor:
    """Fast Guided Filter (He et al., TPAMI 2013; He & Sun 2015) on 1-ch src.
    guide: (B, C, H, W) where C=1 or 3; src: (B, 1, H, W).
    When subsample > 1, linear coefficients (a, b) are computed at H/s x W/s and
    bilinearly upsampled before applying to full-resolution guide (4x speedup at s=2).
    """
    H, W = guide.shape[-2:]
    if subsample > 1:
        hs, ws = max(1, H // subsample), max(1, W // subsample)
        rs = max(1, r // subsample)
        g_sub = F.interpolate(guide, size=(hs, ws), mode="bilinear", align_corners=False)
        s_sub = F.interpolate(src, size=(hs, ws), mode="bilinear", align_corners=False)
    else:
        g_sub, s_sub, rs = guide, src, r

    if guide.shape[1] == 1:
        mean_I = _box_mean(g_sub, rs)
        mean_p = _box_mean(s_sub, rs)
        corr_I = _box_mean(g_sub * g_sub, rs)
        corr_Ip = _box_mean(g_sub * s_sub, rs)
        var_I = corr_I - mean_I * mean_I
        cov_Ip = corr_Ip - mean_I * mean_p
        a = cov_Ip / (var_I + eps)
        b = mean_p - a * mean_I
        ma = _box_mean(a, rs)
        mb = _box_mean(b, rs)
        if subsample > 1:
            ma = F.interpolate(ma, size=(H, W), mode="bilinear", align_corners=False)
            mb = F.interpolate(mb, size=(H, W), mode="bilinear", align_corners=False)
        return ma * guide + mb

    # 3-channel RGB Guided Filter (closed-form 3x3 covariance inversion per pixel)
    I0, I1, I2 = g_sub[:, 0:1], g_sub[:, 1:2], g_sub[:, 2:3]
    mI0, mI1, mI2 = _box_mean(I0, rs), _box_mean(I1, rs), _box_mean(I2, rs)
    mp = _box_mean(s_sub, rs)

    v00 = _box_mean(I0 * I0, rs) - mI0 * mI0 + eps
    v01 = _box_mean(I0 * I1, rs) - mI0 * mI1
    v02 = _box_mean(I0 * I2, rs) - mI0 * mI2
    v11 = _box_mean(I1 * I1, rs) - mI1 * mI1 + eps
    v12 = _box_mean(I1 * I2, rs) - mI1 * mI2
    v22 = _box_mean(I2 * I2, rs) - mI2 * mI2 + eps

    c0 = _box_mean(I0 * s_sub, rs) - mI0 * mp
    c1 = _box_mean(I1 * s_sub, rs) - mI1 * mp
    c2 = _box_mean(I2 * s_sub, rs) - mI2 * mp

    inv00 = v11 * v22 - v12 * v12
    inv01 = v02 * v12 - v01 * v22
    inv02 = v01 * v12 - v02 * v11
    inv11 = v00 * v22 - v02 * v02
    inv12 = v01 * v02 - v00 * v12
    inv22 = v00 * v11 - v01 * v01
    det = v00 * inv00 + v01 * inv01 + v02 * inv02 + 1e-12

    a0 = (inv00 * c0 + inv01 * c1 + inv02 * c2) / det
    a1 = (inv01 * c0 + inv11 * c1 + inv12 * c2) / det
    a2 = (inv02 * c0 + inv12 * c1 + inv22 * c2) / det
    b = mp - a0 * mI0 - a1 * mI1 - a2 * mI2

    ma0, ma1, ma2, mb = _box_mean(a0, rs), _box_mean(a1, rs), _box_mean(a2, rs), _box_mean(b, rs)
    if subsample > 1:
        ma0 = F.interpolate(ma0, size=(H, W), mode="bilinear", align_corners=False)
        ma1 = F.interpolate(ma1, size=(H, W), mode="bilinear", align_corners=False)
        ma2 = F.interpolate(ma2, size=(H, W), mode="bilinear", align_corners=False)
        mb = F.interpolate(mb, size=(H, W), mode="bilinear", align_corners=False)

    return ma0 * guide[:, 0:1] + ma1 * guide[:, 1:2] + ma2 * guide[:, 2:3] + mb


def joint_guided_residual_upsample(
    r_bilin: torch.Tensor,
    log_d_cam: torch.Tensor,
    rgb_f32: torch.Tensor,
    radius: int = 8,
    eps_d: float = 2e-3,
    eps_rgb: float = 5e-3,
    rgb_weight: float = 0.5,
) -> torch.Tensor:
    """Refine bilinearly upsampled 35x46 residual R_bilin using log D_cam + depth-gated RGB guidance.

    Uses Fast Guided Filter (subsample=2) for 4x speedup while preserving full-resolution edges.
    """
    H, W = log_d_cam.shape[-2:]
    if r_bilin.shape[-2:] != (H, W):
        r_bilin = F.interpolate(r_bilin, size=(H, W), mode="bilinear", align_corners=False)

    r_d = fast_guided_filter(log_d_cam, r_bilin, r=radius, eps=eps_d, subsample=2)
    if rgb_weight <= 0.0:
        return r_d

    d_max = F.max_pool2d(F.pad(log_d_cam, (3, 3, 3, 3), mode="replicate"), 7, 1)
    d_min = -F.max_pool2d(F.pad(-log_d_cam, (3, 3, 3, 3), mode="replicate"), 7, 1)
    d_range = d_max - d_min
    gate = ((d_range - 0.05) / 0.10).clamp(0.0, 1.0)

    r_rgb = fast_guided_filter(rgb_f32, r_bilin, r=radius, eps=eps_rgb, subsample=2)
    return (1.0 - rgb_weight * gate) * r_d + (rgb_weight * gate) * r_rgb


def compute_depth_gate_and_grad(
    log_d: torch.Tensor,
    rgb_f32: torch.Tensor | None = None,
    gate_r: int = 3,
    tau_lo: float = 0.10,
    tau_hi: float = 0.22,
    slope_lo: float = 0.025,
    slope_hi: float = 0.060,
    rgb_lo: float = 0.03,
    rgb_hi: float = 0.10,
):
    """Co-located Depth-Jump x RGB-Contour gate M_edge in [0, 1].

    1. Depth range gate: rejects flat regions (zero texture copy).
    2. Peak local depth-slope gate: rejects smooth oblique planes (floors/walls) so
       sloped surfaces never staircase.
    3. Co-located RGB contour gate (when rgb_f32 is provided): rejects color-ambiguous
       edges where RGB cannot localize the boundary (prevents mis-snapping).
    """
    k = 2 * gate_r + 1
    d_max = F.max_pool2d(F.pad(log_d, (gate_r, gate_r, gate_r, gate_r), mode="replicate"), k, 1)
    d_min = -F.max_pool2d(F.pad(-log_d, (gate_r, gate_r, gate_r, gate_r), mode="replicate"), k, 1)
    d_range = d_max - d_min
    gate_range = ((d_range - tau_lo) / max(tau_hi - tau_lo, 1e-4)).clamp(0.0, 1.0)

    # Central difference log-depth gradient magnitude
    lp = F.pad(log_d, (1, 1, 1, 1), mode="replicate")
    gx = 0.5 * (lp[:, :, 1:-1, 2:] - lp[:, :, 1:-1, :-2])
    gy = 0.5 * (lp[:, :, 2:, 1:-1] - lp[:, :, :-2, 1:-1])
    grad_mag = torch.sqrt(gx * gx + gy * gy + 1e-12)

    # Local peak slope in neighborhood (true step edges have steep peak gradient; smooth floors do not)
    if slope_hi > slope_lo and slope_lo > 0:
        peak_slope = F.max_pool2d(F.pad(grad_mag, (gate_r, gate_r, gate_r, gate_r), mode="replicate"), k, 1)
        gate_slope = ((peak_slope - slope_lo) / max(slope_hi - slope_lo, 1e-4)).clamp(0.0, 1.0)
        gate = gate_range * gate_slope
    else:
        gate = gate_range

    # Co-located RGB contour confidence
    if rgb_f32 is not None and rgb_hi > rgb_lo and rgb_lo > 0:
        rp = F.pad(rgb_f32, (1, 1, 1, 1), mode="replicate")
        rgx = 0.5 * (rp[:, :, 1:-1, 2:] - rp[:, :, 1:-1, :-2])
        rgy = 0.5 * (rp[:, :, 2:, 1:-1] - rp[:, :, :-2, 1:-1])
        rgb_gmag = torch.sqrt((rgx * rgx + rgy * rgy).sum(dim=1, keepdim=True) + 1e-12)
        peak_rgb = F.max_pool2d(F.pad(rgb_gmag, (gate_r, gate_r, gate_r, gate_r), mode="replicate"), k, 1)
        gate_rgb = ((peak_rgb - rgb_lo) / max(rgb_hi - rgb_lo, 1e-4)).clamp(0.0, 1.0)
        gate = gate * gate_rgb

    return gate, grad_mag, d_range


def anchor_color_guided_snapping(
    log_d: torch.Tensor,
    rgb_f32: torch.Tensor,
    radius: int = 5,
    sigma_c: float = 0.08,
    sigma_s: float = 5.0,
    sigma_g: float = 0.03,
    sigma_d: float = 0.0,
    mode: str = "weighted_median",
    strength: float = 1.0,
    use_gate: bool = True,
    gate_r: int = 3,
    tau_lo: float = 0.10,
    tau_hi: float = 0.22,
    slope_lo: float = 0.025,
    slope_hi: float = 0.060,
    rgb_lo: float = 0.03,
    rgb_hi: float = 0.10,
    max_shift: float = 0.30,
    iters: int = 1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Plateau-Anchor Color-Guided Boundary Snapping (anti-texture-copy, sparse-masked).

    Inside co-located depth-jump x RGB-contour bands (gate > 0), snaps blurry ViT ramp
    pixels onto clean plateau anchor neighbors (low |grad log D(q)|) sharing similar RGB.
    Outside discontinuity bands (gate == 0), pixels are 100% untouched -> ZERO texture copy.
    """
    B, _, H, W = log_d.shape
    cur = log_d
    first_gate = None

    offsets = []
    r2 = radius * radius + 0.5
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            d2 = float(dx * dx + dy * dy)
            if d2 <= r2:
                offsets.append((dy, dx, d2))

    inv_2sc2 = 0.5 / (sigma_c * sigma_c)
    inv_2ss2 = 0.5 / (sigma_s * sigma_s)
    inv_2sd2 = (0.5 / (sigma_d * sigma_d)) if sigma_d > 0 else 0.0

    for _it in range(iters):
        gate, grad_mag, _ = compute_depth_gate_and_grad(
            cur, rgb_f32=rgb_f32, gate_r=gate_r,
            tau_lo=tau_lo, tau_hi=tau_hi,
            slope_lo=slope_lo, slope_hi=slope_hi,
            rgb_lo=rgb_lo, rgb_hi=rgb_hi,
        )
        eff_gate = gate if use_gate else torch.ones_like(gate)
        if first_gate is None:
            first_gate = eff_gate

        if sigma_g > 0:
            anchor = torch.exp(-0.5 * (grad_mag / sigma_g) ** 2)
        else:
            anchor = torch.ones_like(grad_mag)

        pad_d = F.pad(cur, (radius, radius, radius, radius), mode="replicate")
        pad_rgb = F.pad(rgb_f32, (radius, radius, radius, radius), mode="replicate")
        pad_anc = F.pad(anchor, (radius, radius, radius, radius), mode="replicate")

        out = cur.clone()
        for b in range(B):
            g_b = eff_gate[b, 0]
            ys, xs = torch.where(g_b > 1e-4)
            n_act = ys.numel()
            if n_act == 0:
                continue
            rgb_c = rgb_f32[b, :, ys, xs]  # (3, N)
            d_c = cur[b, 0, ys, xs]        # (N,)
            g_act = g_b[ys, xs]            # (N,)

            if mode == "weighted_mean":
                w_sum = torch.zeros(n_act, device=cur.device, dtype=cur.dtype)
                wd_sum = torch.zeros(n_act, device=cur.device, dtype=cur.dtype)
                for dy, dx, dist2 in offsets:
                    py = ys + radius + dy
                    px = xs + radius + dx
                    d_q = pad_d[b, 0, py, px]
                    rgb_q = pad_rgb[b, :, py, px]
                    anc_q = pad_anc[b, 0, py, px]
                    c_diff2 = ((rgb_c - rgb_q) ** 2).sum(dim=0)
                    expo = -c_diff2 * inv_2sc2 - dist2 * inv_2ss2
                    if inv_2sd2 > 0:
                        expo = expo - ((d_c - d_q) ** 2) * inv_2sd2
                    w = torch.exp(expo) * anc_q
                    w_sum = w_sum + w
                    wd_sum = wd_sum + w * d_q
                snapped = wd_sum / w_sum.clamp_min(1e-8)
            elif mode == "weighted_median":
                K = len(offsets)
                d_mat = torch.empty((n_act, K), device=cur.device, dtype=cur.dtype)
                w_mat = torch.empty((n_act, K), device=cur.device, dtype=cur.dtype)
                for idx_o, (dy, dx, dist2) in enumerate(offsets):
                    py = ys + radius + dy
                    px = xs + radius + dx
                    d_q = pad_d[b, 0, py, px]
                    d_mat[:, idx_o] = d_q
                    rgb_q = pad_rgb[b, :, py, px]
                    anc_q = pad_anc[b, 0, py, px]
                    c_diff2 = ((rgb_c - rgb_q) ** 2).sum(dim=0)
                    expo = -c_diff2 * inv_2sc2 - dist2 * inv_2ss2
                    if inv_2sd2 > 0:
                        expo = expo - ((d_c - d_q) ** 2) * inv_2sd2
                    w_mat[:, idx_o] = torch.exp(expo) * anc_q
                d_sorted, order = torch.sort(d_mat, dim=1)
                w_sorted = torch.gather(w_mat, 1, order)
                cdf = torch.cumsum(w_sorted, dim=1)
                half = 0.5 * cdf[:, -1:]
                med_idx = (cdf >= half).to(torch.int64).argmax(dim=1, keepdim=True)
                snapped = torch.gather(d_sorted, 1, med_idx).squeeze(1)
            else:
                raise ValueError(f"Unknown mode: {mode}")

            delta = (snapped - d_c).clamp(-max_shift, max_shift)
            out[b, 0, ys, xs] = d_c + (strength * g_act) * delta
        cur = out

    return cur, first_gate


def apply_pipeline_variant(
    d_cam: np.ndarray,
    r_coarse: np.ndarray | None,
    d_v1: np.ndarray,
    rgb_u8: np.ndarray,
    variant: str,
    params: dict | None = None,
    device=None,
) -> np.ndarray:
    """Unified entry point for all Direction C variants and ablations.

    Note: when r_coarse is None (e.g., cached test_predictions.h5 where only d_cam & d_v1 exist),
    we can either derive r_coarse by adaptive pooling log(d_v1 / d_cam) to 35x46 OR pass exact r_coarse
    from the frozen head. In dev & test evaluation we use exact r_coarse whenever available.
    """
    if device is None:
        device = torch.device("cpu")
    p = params or {}

    if variant == "v1_bilinear":
        return d_v1.astype(np.float32)

    with torch.inference_mode():
        rgb_t = torch.from_numpy(rgb_u8.astype(np.float32) / 255.0).permute(2, 0, 1)[None].to(device)
        log_d_cam = torch.from_numpy(np.log(np.clip(d_cam.astype(np.float32), 1e-6, None)))[None, None].to(device)
        log_d_v1 = torch.from_numpy(np.log(np.clip(d_v1.astype(np.float32), 1e-6, None)))[None, None].to(device)

        if variant == "naive_rgb_guided":
            out_log = fast_guided_filter(rgb_t, log_d_v1, r=int(p.get("r", 8)), eps=float(p.get("eps", 1e-3)))
            return torch.exp(out_log).squeeze().cpu().numpy().astype(np.float32)

        if r_coarse is not None:
            rc_t = torch.from_numpy(r_coarse.astype(np.float32))[None, None].to(device)
        else:
            rc_t = log_d_v1 - log_d_cam

        if variant == "guided_res_only":
            r_up = joint_guided_residual_upsample(
                rc_t, log_d_cam, rgb_t,
                radius=int(p.get("res_r", 8)),
                eps_d=float(p.get("eps_d", 2e-3)),
                eps_rgb=float(p.get("eps_rgb", 5e-3)),
                rgb_weight=float(p.get("rgb_weight", 0.5)),
            )
            return torch.exp(log_d_cam + r_up).squeeze().cpu().numpy().astype(np.float32)

        if variant == "ungated_snap":
            r_up = joint_guided_residual_upsample(
                rc_t, log_d_cam, rgb_t,
                radius=int(p.get("res_r", 8)),
                eps_d=float(p.get("eps_d", 2e-3)),
                eps_rgb=float(p.get("eps_rgb", 5e-3)),
                rgb_weight=float(p.get("rgb_weight", 0.5)),
            )
            base_log = log_d_cam + r_up
            out_log, _ = anchor_color_guided_snapping(
                base_log, rgb_t,
                radius=int(p.get("snap_r", 5)),
                sigma_c=float(p.get("sigma_c", 0.08)),
                sigma_s=float(p.get("sigma_s", 5.0)),
                sigma_g=float(p.get("sigma_g", 0.03)),
                sigma_d=float(p.get("sigma_d", 0.0)),
                mode=str(p.get("mode", "weighted_median")),
                strength=float(p.get("strength", 1.0)),
                use_gate=False,
                iters=int(p.get("iters", 1)),
                max_shift=float(p.get("max_shift", 0.30)),
            )
            return torch.exp(out_log).squeeze().cpu().numpy().astype(np.float32)

        if variant == "gated_snap_no_anchor":
            r_up = joint_guided_residual_upsample(
                rc_t, log_d_cam, rgb_t,
                radius=int(p.get("res_r", 8)),
                eps_d=float(p.get("eps_d", 2e-3)),
                eps_rgb=float(p.get("eps_rgb", 5e-3)),
                rgb_weight=float(p.get("rgb_weight", 0.5)),
            )
            base_log = log_d_cam + r_up
            out_log, _ = anchor_color_guided_snapping(
                base_log, rgb_t,
                radius=int(p.get("snap_r", 5)),
                sigma_c=float(p.get("sigma_c", 0.08)),
                sigma_s=float(p.get("sigma_s", 5.0)),
                sigma_g=0.0,
                sigma_d=float(p.get("sigma_d", 0.0)),
                mode=str(p.get("mode", "weighted_median")),
                strength=float(p.get("strength", 1.0)),
                use_gate=True,
                gate_r=int(p.get("gate_r", 3)),
                tau_lo=float(p.get("tau_lo", 0.10)),
                tau_hi=float(p.get("tau_hi", 0.22)),
                slope_lo=float(p.get("slope_lo", 0.025)),
                slope_hi=float(p.get("slope_hi", 0.060)),
                rgb_lo=float(p.get("rgb_lo", 0.03)),
                rgb_hi=float(p.get("rgb_hi", 0.10)),
                iters=int(p.get("iters", 1)),
                max_shift=float(p.get("max_shift", 0.30)),
            )
            return torch.exp(out_log).squeeze().cpu().numpy().astype(np.float32)

        if variant == "gated_anchor_full":
            r_up = joint_guided_residual_upsample(
                rc_t, log_d_cam, rgb_t,
                radius=int(p.get("res_r", 8)),
                eps_d=float(p.get("eps_d", 2e-3)),
                eps_rgb=float(p.get("eps_rgb", 5e-3)),
                rgb_weight=float(p.get("rgb_weight", 0.5)),
            )
            base_log = log_d_cam + r_up
            out_log, _ = anchor_color_guided_snapping(
                base_log, rgb_t,
                radius=int(p.get("snap_r", 5)),
                sigma_c=float(p.get("sigma_c", 0.08)),
                sigma_s=float(p.get("sigma_s", 5.0)),
                sigma_g=float(p.get("sigma_g", 0.03)),
                sigma_d=float(p.get("sigma_d", 0.0)),
                mode=str(p.get("mode", "weighted_median")),
                strength=float(p.get("strength", 1.0)),
                use_gate=True,
                gate_r=int(p.get("gate_r", 3)),
                tau_lo=float(p.get("tau_lo", 0.10)),
                tau_hi=float(p.get("tau_hi", 0.22)),
                slope_lo=float(p.get("slope_lo", 0.025)),
                slope_hi=float(p.get("slope_hi", 0.060)),
                rgb_lo=float(p.get("rgb_lo", 0.03)),
                rgb_hi=float(p.get("rgb_hi", 0.10)),
                iters=int(p.get("iters", 1)),
                max_shift=float(p.get("max_shift", 0.30)),
            )
            return torch.exp(out_log).squeeze().cpu().numpy().astype(np.float32)

        if variant == "raw_gated_anchor":
            log_raw = torch.from_numpy(np.log(np.clip(d_cam.astype(np.float32), 1e-6, None)))[None, None].to(device)
            out_log, _ = anchor_color_guided_snapping(
                log_raw, rgb_t,
                radius=int(p.get("snap_r", 5)),
                sigma_c=float(p.get("sigma_c", 0.08)),
                sigma_s=float(p.get("sigma_s", 5.0)),
                sigma_g=float(p.get("sigma_g", 0.03)),
                sigma_d=float(p.get("sigma_d", 0.0)),
                mode=str(p.get("mode", "weighted_median")),
                strength=float(p.get("strength", 1.0)),
                use_gate=True,
                gate_r=int(p.get("gate_r", 3)),
                tau_lo=float(p.get("tau_lo", 0.10)),
                tau_hi=float(p.get("tau_hi", 0.22)),
                slope_lo=float(p.get("slope_lo", 0.025)),
                slope_hi=float(p.get("slope_hi", 0.060)),
                rgb_lo=float(p.get("rgb_lo", 0.03)),
                rgb_hi=float(p.get("rgb_hi", 0.10)),
                iters=int(p.get("iters", 1)),
                max_shift=float(p.get("max_shift", 0.30)),
            )
            return torch.exp(out_log).squeeze().cpu().numpy().astype(np.float32)

        raise ValueError(f"Unknown variant: {variant}")
