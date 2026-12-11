"""Stage 1 B++/D Heads: Geometry-aware, regularized, OOD/uncertainty-gated & multi-scale heads.

Every normalization statistic, PCA subspace, and OOD distribution parameter is fit
strictly inside the training fold (fit_idx) — zero leakage across folds or test data.
All residual heads are strictly zero-initialized at output so epoch 0 starts cleanly at
the camera-calibrated baseline.
"""
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def make_coord_grid(H: int = 35, W: int = 46, device=None, dtype=torch.float32) -> torch.Tensor:
    """Exact align_corners=False pixel-center coordinate grid: (1, 3, H, W) -> (u, v, r_centered)."""
    ys = (2.0 * (torch.arange(H, device=device, dtype=dtype) + 0.5) / H) - 1.0
    xs = (2.0 * (torch.arange(W, device=device, dtype=dtype) + 0.5) / W) - 1.0
    vv, uu = torch.meshgrid(ys, xs, indexing="ij")
    rr = torch.sqrt(uu * uu + vv * vv)
    rr = rr - rr.mean()
    return torch.stack([uu, vv, rr], dim=0)[None]  # (1, 3, H, W)


def compute_fold_stats(features_t: torch.Tensor, z_np: np.ndarray, fit_idx: np.ndarray, pca_k: int = 32):
    """Compute all feature normalization, PCA subspace, and OOD reference stats strictly on fit_idx."""
    idx_t = torch.as_tensor(fit_idx, device=features_t.device, dtype=torch.long)
    x = features_t.index_select(0, idx_t).float()  # (N_fit, 322, 35, 46)
    means = x.mean((2, 3))                         # (N_fit, 322)
    mu = means.mean(0)                             # (322,)
    std = means.std(0, unbiased=False).clamp_min(1e-3)
    localstd = x.var((2, 3), unbiased=False).mean(0).sqrt().clamp_min(1e-3)

    # Standardized global vectors on training fold for PCA & OOD statistics
    p_std = ((means - mu[None]) / std[None]).clamp(-6.0, 6.0)  # (N_fit, 322)
    # Centered SVD for top-k PCA basis U_k: (322, pca_k)
    p_c = p_std - p_std.mean(0, keepdim=True)
    _, _, vh = torch.linalg.svd(p_c, full_matrices=False)
    basis = vh[:pca_k].T.contiguous()  # (322, pca_k)
    proj = p_c @ basis                 # (N_fit, pca_k)
    recon = proj @ basis.T
    d_ood = torch.sqrt((p_std ** 2).mean(dim=1))           # (N_fit,)
    d_perp = torch.sqrt(((p_c - recon) ** 2).mean(dim=1))  # (N_fit,)

    # Per-image log-confidence spatial stats (channel 321)
    log_conf = x[:, 321]                                   # (N_fit, 35, 46)
    conf_mean = log_conf.mean((1, 2))
    conf_std = log_conf.std((1, 2), unbiased=False)

    z_fit = torch.as_tensor(z_np[fit_idx], device=features_t.device, dtype=torch.float32)
    z_mean = z_fit.mean()
    z_std = z_fit.std(unbiased=False).clamp_min(1e-3)
    z_abs_dev = (z_fit - z_mean).abs()

    # Pack scalar OOD normalization buffers (6-dim uncertainty vector u_vec)
    u_fit = torch.stack([
        d_ood,
        d_perp,
        z_abs_dev,
        z_fit - z_mean,
        conf_mean,
        conf_std,
    ], dim=1)  # (N_fit, 6)
    u_mu = u_fit.mean(0)
    u_std = u_fit.std(0, unbiased=False).clamp_min(1e-3)

    # Also store mean/std of log_depth (ch 320) for v*log_d interaction normalization
    ld_mean = x[:, 320].mean()
    ld_std = x[:, 320].std(unbiased=False).clamp_min(1e-3)

    return {
        "mu": mu.detach().cpu(),
        "std": std.detach().cpu(),
        "localstd": localstd.detach().cpu(),
        "pca_mean": p_std.mean(0).detach().cpu(),
        "pca_basis": basis.detach().cpu(),
        "u_mu": u_mu.detach().cpu(),
        "u_std": u_std.detach().cpu(),
        "z_mean": float(z_mean.item()),
        "z_std": float(z_std.item()),
        "ld_mean": float(ld_mean.item()),
        "ld_std": float(ld_std.item()),
    }


class UnifiedCalibrationHead(nn.Module):
    """Configurable Stage 1 B++/D calibration head supporting all controlled ablations.

    Config flags:
      - global_bottleneck: int (0 = direct 322->1 as in v1; >0 = 322->bottleneck->1 with SiLU+Dropout)
      - global_use_pca: bool (project global features through fold-fitted PCA basis before global head)
      - global_dropout: float
      - use_geom_priors: bool (append u, v, r, v*log_d to local grid and z_norm to global)
      - use_ood_gate: bool (predict camera-slope damping gamma_cam and residual damping gamma_glob/loc)
      - local_arch: 'mlp1x1' (v1 exact) | 'linear1x1' | 'multiscale_dw' (3x3 + dilated 3x3 DWConv)
      - local_hidden: int (16 for v1, 24 or 32 for multiscale_dw)
      - local_dropout: float
      - bound: float (0.25 for v1, 0.35 or 0.38 with OOD gating)
    """

    def __init__(self, stats: dict, cfg: dict):
        super().__init__()
        self.cfg = dict(cfg)
        self.use_geom = bool(cfg.get("use_geom_priors", False))
        self.use_ood = bool(cfg.get("use_ood_gate", False))
        self.ood_gate_cam = bool(cfg.get("ood_gate_cam", True))
        self.global_use_pca = bool(cfg.get("global_use_pca", False))
        self.local_arch = str(cfg.get("local_arch", "mlp1x1"))
        self.bound = float(cfg.get("bound", 0.25))

        # Register fold-strict normalization & PCA buffers
        self.register_buffer("mu", stats["mu"].float().view(1, 322, 1, 1))
        self.register_buffer("std", stats["std"].float().view(1, 322, 1, 1))
        self.register_buffer("localstd", stats["localstd"].float().view(1, 322, 1, 1))
        self.register_buffer("pca_mean", stats["pca_mean"].float().view(1, 322))
        self.register_buffer("pca_basis", stats["pca_basis"].float())  # (322, K)
        self.register_buffer("u_mu", stats["u_mu"].float().view(1, 6))
        self.register_buffer("u_std", stats["u_std"].float().view(1, 6))
        self.register_buffer("z_mean", torch.tensor(stats["z_mean"], dtype=torch.float32))
        self.register_buffer("z_std", torch.tensor(stats["z_std"], dtype=torch.float32))
        self.register_buffer("ld_mean", torch.tensor(stats["ld_mean"], dtype=torch.float32))
        self.register_buffer("ld_std", torch.tensor(stats["ld_std"], dtype=torch.float32))
        self.register_buffer("coord_grid", make_coord_grid(35, 46))  # (1, 3, 35, 46)

        # ---- Global Branch ----
        g_in = self.pca_basis.shape[1] if self.global_use_pca else 322
        if self.use_geom:
            g_in += 2  # (z_norm, z_norm^2) for nonlinear focal-scale residual!
        g_hid = int(cfg.get("global_bottleneck", 0))
        g_drop = float(cfg.get("global_dropout", 0.0))
        if g_hid > 0:
            layers = [nn.Linear(g_in, g_hid), nn.LayerNorm(g_hid), nn.SiLU()]
            if g_drop > 0:
                layers.append(nn.Dropout(g_drop))
            out_lin = nn.Linear(g_hid, 1)
            nn.init.zeros_(out_lin.weight)
            nn.init.zeros_(out_lin.bias)
            layers.append(out_lin)
            self.global_head = nn.Sequential(*layers)
        else:
            layers = []
            if g_drop > 0:
                layers.append(nn.Dropout(g_drop))
            out_lin = nn.Linear(g_in, 1)
            nn.init.zeros_(out_lin.weight)
            nn.init.zeros_(out_lin.bias)
            layers.append(out_lin)
            self.global_head = nn.Sequential(*layers)

        # ---- Local Spatial Branch ----
        l_in = 322 + (4 if self.use_geom else 0)  # + (u, v, r, v*log_d_norm)
        l_hid = int(cfg.get("local_hidden", 16))
        l_drop = float(cfg.get("local_dropout", 0.0))

        if self.local_arch == "linear1x1":
            self.local_proj = None
            self.local_ctx = None
            self.local_out = nn.Conv2d(l_in, 1, 1, bias=False)
            nn.init.zeros_(self.local_out.weight)
        elif self.local_arch == "mlp1x1":
            proj = [nn.Conv2d(l_in, l_hid, 1), nn.SiLU()]
            if l_drop > 0:
                proj.append(nn.Dropout2d(l_drop))
            self.local_proj = nn.Sequential(*proj)
            self.local_ctx = None
            self.local_out = nn.Conv2d(l_hid, 1, 1, bias=False)
            nn.init.zeros_(self.local_out.weight)
        elif self.local_arch == "multiscale_dw":
            proj = [nn.Conv2d(l_in, l_hid, 1), nn.GroupNorm(4, l_hid), nn.SiLU()]
            if l_drop > 0:
                proj.append(nn.Dropout2d(l_drop))
            self.local_proj = nn.Sequential(*proj)
            # Parallel 3x3 DWConv (local) + dilated 3x3 (d=2) DWConv (wider room layout), zero-init residual!
            self.dw1 = nn.Conv2d(l_hid, l_hid, 3, padding=1, groups=l_hid, bias=False)
            self.dw2 = nn.Conv2d(l_hid, l_hid, 3, padding=2, dilation=2, groups=l_hid, bias=False)
            nn.init.zeros_(self.dw1.weight)
            nn.init.zeros_(self.dw2.weight)
            self.ctx_mix = nn.Sequential(nn.Conv2d(l_hid, l_hid, 1), nn.SiLU())
            self.local_ctx = True
            self.local_out = nn.Conv2d(l_hid, 1, 1, bias=False)
            nn.init.zeros_(self.local_out.weight)
        else:
            raise ValueError(f"Unknown local_arch: {self.local_arch}")

        # ---- Uncertainty / OOD Gate (Direction D) ----
        if self.use_ood:
            # Tiny 6 -> 12 -> 2 MLP predicting (gamma_cam_logit, gamma_glob_logit)
            # Initialized near +2.2 (sigmoid ~ 0.90) so step-0 starts cleanly near unattenuated camera!
            self.ood_net = nn.Sequential(
                nn.Linear(6, 12),
                nn.SiLU(),
                nn.Linear(12, 2),
            )
            nn.init.zeros_(self.ood_net[-1].weight)
            ood_bias = float(cfg.get("ood_init_bias", 2.5))
            nn.init.constant_(self.ood_net[-1].bias, ood_bias)
            # Pixel-level confidence gate on local residual: 2 channels (log_conf_std, |t_ld_local|) -> 1
            self.loc_gate = nn.Conv2d(2, 1, 1)
            nn.init.zeros_(self.loc_gate.weight)
            nn.init.constant_(self.loc_gate.bias, ood_bias)
        else:
            self.ood_net = None
            self.loc_gate = None

    def compute_uncertainty_vec(self, t: torch.Tensor, p_std_2d: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        """Compute standardized 6-dim uncertainty/OOD vector from single forward pass."""
        p_c = p_std_2d - self.pca_mean
        recon = (p_c @ self.pca_basis) @ self.pca_basis.T
        d_ood = torch.sqrt((p_std_2d ** 2).mean(dim=1))
        d_perp = torch.sqrt(((p_c - recon) ** 2).mean(dim=1))
        z_dev = z - self.z_mean
        log_conf = t[:, 321]
        conf_m = log_conf.mean((1, 2))
        conf_s = log_conf.std((1, 2), unbiased=False)
        u_raw = torch.stack([d_ood, d_perp, z_dev.abs(), z_dev, conf_m, conf_s], dim=1)
        return ((u_raw - self.u_mu) / self.u_std).clamp(-6.0, 6.0)

    def forward(self, t: torch.Tensor, z: torch.Tensor, cam_b: float, cam_a: float, cam_zmean: float):
        """Returns:
          log_scale_cam: (B, 1, 1, 1) camera log-multiplier (optionally OOD-damped!)
          r_grid: (B, 1, 35, 46) bounded spatial log-residual
          aux: dict with diagnostics (gamma_cam, gamma_glob)
        """
        B, C, H, W = t.shape
        p = t.mean((2, 3), keepdim=True)  # (B, 322, 1, 1)
        p_std_2d = ((p.squeeze(-1).squeeze(-1) - self.mu.view(1, 322)) / self.std.view(1, 322)).clamp(-6.0, 6.0)

        # Global input
        g_feat = (p_std_2d - self.pca_mean) @ self.pca_basis if self.global_use_pca else p_std_2d
        if self.use_geom:
            zn = ((z - self.z_mean) / self.z_std).clamp(-5.0, 5.0)[:, None]
            g_feat = torch.cat([g_feat, zn, zn * zn], dim=1)
        g = self.global_head(g_feat).view(B, 1, 1, 1)

        # Local input
        loc_in = ((t - p) / self.localstd).clamp(-6.0, 6.0)
        if self.use_geom:
            coords = self.coord_grid.expand(B, -1, -1, -1)  # (B, 3, 35, 46)
            ld_norm = ((t[:, 320:321] - self.ld_mean) / self.ld_std).clamp(-6.0, 6.0)
            v_ld = coords[:, 1:2] * ld_norm
            loc_in = torch.cat([loc_in, coords, v_ld], dim=1)

        if self.local_arch == "linear1x1":
            local = self.local_out(loc_in)
        elif self.local_arch == "mlp1x1":
            local = self.local_out(self.local_proj(loc_in))
        else:  # multiscale_dw
            h = self.local_proj(loc_in)
            ctx = self.ctx_mix(h + self.dw1(h) + self.dw2(h))
            local = self.local_out(ctx)

        local_zm = local - local.mean((2, 3), keepdim=True)

        # Uncertainty / OOD Gating
        if self.use_ood:
            u_vec = self.compute_uncertainty_vec(t, p_std_2d, z)
            gates = torch.sigmoid(self.ood_net(u_vec))  # (B, 2)
            gamma_cam = gates[:, 0].view(B, 1, 1, 1) if self.ood_gate_cam else torch.ones((B, 1, 1, 1), device=t.device, dtype=t.dtype)
            gamma_glob = gates[:, 1].view(B, 1, 1, 1)
            # Pixel-level local confidence gate
            conf_loc = loc_in[:, 321:322]
            ld_loc = loc_in[:, 320:321].abs()
            gamma_loc = torch.sigmoid(self.loc_gate(torch.cat([conf_loc, ld_loc], dim=1)))
            g_eff = gamma_glob * g
            loc_eff = gamma_loc * local_zm
            loc_eff = loc_eff - loc_eff.mean((2, 3), keepdim=True)
        else:
            gamma_cam = torch.ones((B, 1, 1, 1), device=t.device, dtype=t.dtype)
            gamma_glob = gamma_cam
            g_eff = g
            loc_eff = local_zm

        log_s_cam = cam_b + gamma_cam * (cam_a * (z - cam_zmean).view(B, 1, 1, 1))
        r_grid = self.bound * torch.tanh((g_eff + loc_eff) / self.bound)
        return log_s_cam, r_grid, {"gamma_cam": gamma_cam, "gamma_glob": gamma_glob}

    def parameter_groups(self, base_wd: float, global_wd: float):
        """Separate weight decay for global branch vs local/gate branches."""
        g_params, other_params = [], []
        for name, p in self.named_parameters():
            if not p.requires_grad:
                continue
            if name.startswith("global_head.") and name.endswith(".weight"):
                g_params.append(p)
            else:
                other_params.append(p)
        return [
            {"params": g_params, "weight_decay": global_wd},
            {"params": other_params, "weight_decay": base_wd},
        ]
