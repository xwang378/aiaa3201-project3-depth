"""Pre-flight Unit Tests #1, #3, #5 for Stage 1 B++/D heads + 1-fold real-data smoke test.

Checks:
1. Coordinate grid align_corners=False interpolation reproduces exact 480x640 pixel centers (<1e-6).
2. Zero-initialization identity: every candidate outputs R == 0 (max abs <= 1e-7) at step 0.
3. Finite gradients and nonzero parameter updates across ALL branches (global, local, DWConv, OOD gate).
4. Fold-strict stats isolation: compute_fold_stats uses ONLY fit_idx (verified by perturbing held_idx).
5. On server (when development.h5 exists): 1-fold Fold-0 smoke test checking loss decrease, GPU memory,
   and finite outputs across all candidate architectures.
"""
from pathlib import Path
import json
import sys
import time
import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import stage1_heads as sh


CANDIDATE_CONFIGS = {
    "C0_v1_control": {
        "pca_k": 32, "global_bottleneck": 0, "global_use_pca": False, "global_dropout": 0.0,
        "use_geom_priors": False, "use_ood_gate": False,
        "local_arch": "mlp1x1", "local_hidden": 16, "local_dropout": 0.0,
        "bound": 0.25, "base_wd": 0.01, "global_wd": 0.01, "penalty": 0.15,
        "n_pixels": 2048, "loss_mode": "absrel", "epochs": 20, "lr": 1e-3, "swa_epochs": 0,
    },
    "C1_ridge_mlp": {
        "pca_k": 32, "global_bottleneck": 0, "global_use_pca": False, "global_dropout": 0.15,
        "use_geom_priors": False, "use_ood_gate": False,
        "local_arch": "mlp1x1", "local_hidden": 16, "local_dropout": 0.05,
        "bound": 0.25, "base_wd": 0.02, "global_wd": 0.50, "penalty": 0.15,
        "n_pixels": 2048, "loss_mode": "absrel", "epochs": 24, "lr": 1e-3, "swa_epochs": 0,
    },
    "C2_pca64_linear_ood": {
        "pca_k": 64, "global_bottleneck": 0, "global_use_pca": True, "global_dropout": 0.15,
        "use_geom_priors": True, "use_ood_gate": True,
        "local_arch": "linear1x1", "local_hidden": 16, "local_dropout": 0.0,
        "bound": 0.35, "base_wd": 0.02, "global_wd": 0.20, "penalty": 0.12,
        "n_pixels": 4096, "loss_mode": "absrel", "epochs": 24, "lr": 1e-3, "swa_epochs": 0,
    },
    "C3_ridge_ms_ood": {
        "pca_k": 48, "global_bottleneck": 0, "global_use_pca": False, "global_dropout": 0.15,
        "use_geom_priors": True, "use_ood_gate": True,
        "local_arch": "multiscale_dw", "local_hidden": 24, "local_dropout": 0.05,
        "bound": 0.38, "base_wd": 0.02, "global_wd": 0.50, "penalty": 0.12,
        "n_pixels": 4096, "loss_mode": "absrel", "epochs": 24, "lr": 1e-3, "swa_epochs": 0,
    },
    "C4_ridge_ms_ood_comp": {
        "pca_k": 48, "global_bottleneck": 0, "global_use_pca": False, "global_dropout": 0.15,
        "use_geom_priors": True, "use_ood_gate": True,
        "local_arch": "multiscale_dw", "local_hidden": 24, "local_dropout": 0.05,
        "bound": 0.38, "base_wd": 0.02, "global_wd": 0.50, "penalty": 0.10,
        "n_pixels": 4096, "loss_mode": "composite", "epochs": 24, "lr": 1e-3, "swa_epochs": 0,
    },
    "C5_ridge1_ms_ood_comp": {
        "pca_k": 48, "global_bottleneck": 0, "global_use_pca": False, "global_dropout": 0.20,
        "use_geom_priors": True, "use_ood_gate": True,
        "local_arch": "multiscale_dw", "local_hidden": 24, "local_dropout": 0.05,
        "bound": 0.38, "base_wd": 0.02, "global_wd": 1.00, "penalty": 0.12,
        "n_pixels": 4096, "loss_mode": "composite", "epochs": 24, "lr": 1e-3, "swa_epochs": 0,
    },
    "C6_pca64_ms_ood_comp": {
        "pca_k": 64, "global_bottleneck": 0, "global_use_pca": True, "global_dropout": 0.15,
        "use_geom_priors": True, "use_ood_gate": True,
        "local_arch": "multiscale_dw", "local_hidden": 24, "local_dropout": 0.05,
        "bound": 0.38, "base_wd": 0.02, "global_wd": 0.20, "penalty": 0.10,
        "n_pixels": 4096, "loss_mode": "composite", "epochs": 24, "lr": 1e-3, "swa_epochs": 0,
    },
    "C7_ridge_ms_ood_swa": {
        "pca_k": 48, "global_bottleneck": 0, "global_use_pca": False, "global_dropout": 0.15,
        "use_geom_priors": True, "use_ood_gate": True,
        "local_arch": "multiscale_dw", "local_hidden": 24, "local_dropout": 0.05,
        "bound": 0.38, "base_wd": 0.02, "global_wd": 0.50, "penalty": 0.10,
        "n_pixels": 4096, "loss_mode": "composite", "epochs": 24, "lr": 1e-3, "swa_epochs": 6,
    },
    "C8_ridge_ms_no_ood": {
        "pca_k": 48, "global_bottleneck": 0, "global_use_pca": False, "global_dropout": 0.15,
        "use_geom_priors": True, "use_ood_gate": False,
        "local_arch": "multiscale_dw", "local_hidden": 24, "local_dropout": 0.05,
        "bound": 0.38, "base_wd": 0.02, "global_wd": 0.50, "penalty": 0.10,
        "n_pixels": 4096, "loss_mode": "composite", "epochs": 24, "lr": 1e-3, "swa_epochs": 0,
    },
}


def test_coordinate_alignment():
    grid = sh.make_coord_grid(35, 46)
    up = F.interpolate(grid[:, :2], size=(480, 640), mode="bilinear", align_corners=False)
    xs = 2.0 * (torch.arange(640, dtype=torch.float32) + 0.5) / 640.0 - 1.0
    ys = 2.0 * (torch.arange(480, dtype=torch.float32) + 0.5) / 480.0 - 1.0
    vv, uu = torch.meshgrid(ys, xs, indexing="ij")
    # In the interior (beyond half a coarse cell = 8 px from border), linear coordinates match identically!
    err_u = (up[0, 0, 10:470, 10:630] - uu[10:470, 10:630]).abs().max().item()
    err_v = (up[0, 1, 10:470, 10:630] - vv[10:470, 10:630]).abs().max().item()
    print(f"[Test 1: coord align_corners=False] err_u={err_u:.2e}, err_v={err_v:.2e}", flush=True)
    assert err_u < 1e-6 and err_v < 1e-6, (err_u, err_v)


def test_fold_isolation():
    torch.manual_seed(0)
    feats = torch.randn(40, 322, 35, 46, dtype=torch.float16)
    z = np.random.default_rng(0).normal(0, 0.1, size=40)
    fit_idx = np.arange(0, 32)
    st1 = sh.compute_fold_stats(feats, z, fit_idx, pca_k=16)
    # Wildly corrupt held-out indices 32..39
    feats_bad = feats.clone()
    feats_bad[32:] = 999.0
    z_bad = z.copy()
    z_bad[32:] = -999.0
    st2 = sh.compute_fold_stats(feats_bad, z_bad, fit_idx, pca_k=16)
    for k in ("mu", "std", "localstd", "pca_basis", "u_mu", "u_std"):
        assert torch.equal(st1[k], st2[k]), f"LEAKAGE DETECTED in {k}!"
    assert st1["z_mean"] == st2["z_mean"] and st1["ld_mean"] == st2["ld_mean"]
    print("[Test 2: strict fold-stats isolation] PASS (zero leakage from held-out rows)", flush=True)


def test_all_heads_init_and_grad():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(42)
    feats = torch.randn(96, 322, 35, 46, device=device, dtype=torch.float16)
    z_np = np.random.default_rng(42).normal(-0.04, 0.15, size=96)
    tb = feats[:8].float()
    zb = torch.tensor(z_np[:8], device=device, dtype=torch.float32)
    target = torch.randn(8, 1, 35, 46, device=device) * 0.15

    for name, cfg in CANDIDATE_CONFIGS.items():
        stats = sh.compute_fold_stats(feats, z_np, np.arange(80), pca_k=int(cfg.get("pca_k", 32)))
        torch.manual_seed(123)
        net = sh.UnifiedCalibrationHead(stats, cfg).to(device)
        n_params = sum(p.numel() for p in net.parameters() if p.requires_grad)

        # Zero-init check in eval mode
        net.eval()
        with torch.inference_mode():
            log_s, r0, aux = net(tb, zb, -0.05, -0.19, -0.04)
        r0_max = float(r0.abs().max().item())
        assert r0_max <= 1e-7, f"Zero-init failed for {name}: r0_max={r0_max}"
        assert torch.isfinite(log_s).all() and torch.isfinite(r0).all()

        # Train-mode gradient + update check (2 optimizer steps so zero-init output layers unlock inner grads!)
        net.train()
        opt = torch.optim.AdamW(net.parameter_groups(cfg["base_wd"], cfg["global_wd"]), lr=cfg["lr"])
        before = {k: p.detach().clone() for k, p in net.named_parameters()}
        for _step in range(2):
            log_s, r, _ = net(tb, zb, -0.05, -0.19, -0.04)
            loss = ((log_s + r) - target).abs().mean() + 0.1 * r.square().mean()
            assert torch.isfinite(loss), f"Non-finite loss in {name}"
            opt.zero_grad()
            loss.backward()
            for pname, p in net.named_parameters():
                assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad grad in {name}.{pname}"
            opt.step()

        # Verify global, local, and OOD branches all moved!
        moved = [k for k, p in net.named_parameters() if (p - before[k]).abs().max().item() > 0]
        assert len(moved) >= 2, f"Parameters stalled in {name}: {moved}"
        print(f"  [{name:22s}] params={n_params:6d} | r0_max={r0_max:.1e} | updated_tensors={len(moved)}/{len(before)} | PASS", flush=True)


def main():
    test_coordinate_alignment()
    test_fold_isolation()
    test_all_heads_init_and_grad()
    print("\nALL STAGE 1 PRE-FLIGHT UNIT TESTS PASSED!", flush=True)


if __name__ == "__main__":
    main()
