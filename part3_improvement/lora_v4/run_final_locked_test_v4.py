"""Step 6 (DO NOT RUN UNTIL 10-FOLD DUAL-CV PASSES GO/NO-GO):
Final Full-795 Refit of V4 Boundary-Preserving Geometric LoRA (S4_enc4_geo_r8_d3),
Exact In-Place Weight Merging (zero inference overhead),
Phase A Online Streaming 654-Image SHA-256 Lock (ZERO test GT read!),
and Phase B Bit-Exact Verified Official 654-Image NYU Evaluation + Visual Bundle Export.
"""
from collections import defaultdict
import os
from pathlib import Path
import hashlib
import json
import sys
import time

import h5py
import numpy as np
from scipy.io import loadmat
import torch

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
    ROOT / "part3_improvement/results/edge_aware_v2/scripts",
):
    if p.exists() and str(p) not in sys.path:
        sys.path.insert(0, str(p))

from unidepth.models import UniDepthV2
import lora_unidepth as lu
import edge_refinement as er_metrics
import fast_edge_refinement as fast
import run_lora_v4_dual_cv as dcv

DATA = Path(os.environ.get("PROJECT3_DATA_DIR", "/data/disk1/shared/aiaa3201/project3_depth"))
WEIGHTS = Path(os.environ.get("PROJECT3_WEIGHTS_DIR", "/data/disk1/shared/aiaa3201/checkpoints/unidepth_v2_vits14"))
V1 = ROOT / "part3_improvement/results/camera_feature_refiner_v1"
OUT = Path(os.environ.get("PROJECT3_OUT_DIR", str(ROOT / "part3_improvement/results/lora_v4/final_test")))
ARCHIVE_REP_INDICES = [85, 463, 959, 1094, 1150, 1151, 1193, 1097, 1277, 1339]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def avg_dict(rows):
    keys = [k for k in rows[0] if k not in ("position", "index")]
    return {k: float(np.mean([r[k] for r in rows])) for k in keys}


def paired_scene_bootstrap(rows_a, rows_b, scene_by_idx, field: str, n_draws=10000):
    ma = {r["index"]: r[field] for r in rows_a}
    mb = {r["index"]: r[field] for r in rows_b}
    by_s = defaultdict(list)
    for idx in sorted(ma):
        by_s[scene_by_idx[idx]].append(ma[idx] - mb[idx])
    scenes = sorted(by_s)
    s_sum = np.array([sum(by_s[s]) for s in scenes], dtype=np.float64)
    s_cnt = np.array([len(by_s[s]) for s in scenes], dtype=np.float64)
    rng = np.random.Generator(np.random.PCG64(42))
    draws = rng.integers(0, len(scenes), size=(n_draws, len(scenes)))
    diffs = s_sum[draws].sum(axis=1) / s_cnt[draws].sum(axis=1)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    all_d = np.array([ma[i] - mb[i] for i in sorted(ma)])
    return {
        "delta": float(all_d.mean()),
        "median_delta": float(np.median(all_d)),
        "ci_95": [float(lo), float(hi)],
        "images_improved_lower": int((all_d < 0).sum()),
        "images_improved_higher": int((all_d > 0).sum()),
        "total_images": int(len(all_d)),
    }


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    model = UniDepthV2.from_pretrained(str(WEIGHTS), local_files_only=True).to(device).eval()
    base_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    spec = lu.get_nyu_preprocess_spec(model)

    # 1. Load all 795 official trainNdxs ONLY & refit V4 LoRA ONCE!
    dev_ids = loadmat(DATA / "splits.mat")["trainNdxs"].reshape(-1).astype(int) - 1
    test_ids = loadmat(DATA / "splits.mat")["testNdxs"].reshape(-1).astype(int) - 1
    assert len(dev_ids) == 795 and len(test_ids) == 654

    rgbs_dev = np.empty((795, 480, 640, 3), dtype=np.uint8)
    gts_dev = np.empty((795, 480, 640), dtype=np.float32)
    masks_dev = np.empty((795, 480, 640), dtype=bool)
    with h5py.File(DATA / "nyu_depth_v2_labeled.mat", "r") as mat_h5:
        for pos, idx in enumerate(dev_ids):
            rgbs_dev[pos] = mat_h5["images"][int(idx)].transpose(2, 1, 0)
            gts_dev[pos] = mat_h5["depths"][int(idx)].T
            masks_dev[pos] = dcv.make_valid_mask(gts_dev[pos])
    gt_t = torch.from_numpy(gts_dev)[:, None]
    mask_t = torch.from_numpy(masks_dev)[:, None]

    # Pre-extract pretrained D_raw (orig + flip) on 795 dev images for synthetic-edge self-distillation
    raw_orig = torch.empty((795, 1, 480, 640), dtype=torch.float16)
    raw_flip = torch.empty((795, 1, 480, 640), dtype=torch.float16)
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        for s0 in range(0, 795, 16):
            s1 = min(s0 + 16, 795)
            xb = torch.from_numpy(rgbs_dev[s0:s1]).permute(0, 3, 1, 2).to(device)
            do, _ = lu.forward_full_diff(model, xb, spec)
            df, _ = lu.forward_full_diff(model, torch.flip(xb, dims=[3]), spec)
            raw_orig[s0:s1] = do.half().cpu()
            raw_flip[s0:s1] = df.half().cpu()

    print("=== Refitting Final V4 LoRA (S4_enc4_geo_r8_d3) on ALL 795 Dev Images ===", flush=True)
    # Train on all 795 dev images, save tiny LoRA adapter weights (~1.8 MB) BEFORE merging, then merge!
    cfg = dcv.V4_CFG
    torch.manual_seed(20262411)
    torch.cuda.manual_seed_all(20262411)
    lu.unwrap_and_reset(model, base_sd)
    info = lu.inject_lora(
        model, rank=cfg["rank"], alpha=cfg["alpha"], dropout=cfg["dropout"],
        encoder_last_k=cfg["encoder_last_k"],
        adapt_camera_layer=cfg["adapt_camera_layer"], adapt_conv=cfg["adapt_conv"],
    )
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=cfg["wd"])
    epochs, bs = cfg["epochs"], cfg["batch_size"]
    fit_all = np.arange(795)
    steps_per_ep = int(np.ceil(795 / bs))
    total_steps, warmup_steps = epochs * steps_per_ep, steps_per_ep

    def lr_lambda(step):
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + np.cos(np.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    rng = np.random.default_rng(20262411)
    for m in model.modules():
        if isinstance(m, (lu.LoRALinear, lu.LoRAConv2d)):
            m.train()

    l0, l1 = None, None
    for ep in range(epochs):
        perm = rng.permutation(fit_all)
        ep_l = []
        for batch in np.array_split(perm, steps_per_ep):
            flips = rng.random(len(batch)) < 0.5
            xb_l, gb_l, mb_l, rb_l = [], [], [], []
            for i, flp in zip(batch, flips):
                x = torch.from_numpy(rgbs_dev[i]).permute(2, 0, 1)
                g, m = gt_t[i], mask_t[i]
                if flp:
                    x = torch.flip(x, dims=[2]); g = torch.flip(g, dims=[2]); m = torch.flip(m, dims=[2])
                    r = raw_flip[i]
                else:
                    r = raw_orig[i]
                if rng.random() < 0.5:
                    x = (x.float() * float(rng.uniform(0.92, 1.08)) + float(rng.uniform(-8.0, 8.0))).clamp(0.0, 255.0).to(torch.uint8)
                xb_l.append(x); gb_l.append(g); mb_l.append(m); rb_l.append(r)
            xb = torch.stack(xb_l, dim=0).to(device)
            gb = torch.stack(gb_l, dim=0).to(device)
            mb = torch.stack(mb_l, dim=0).to(device)
            rb = torch.stack(rb_l, dim=0).to(device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred, _ = lu.forward_full_diff(model, xb, spec)
                loss = dcv.compute_sharp_loss(pred, gb, rb, mb, cfg)
            assert torch.isfinite(loss)
            loss.backward()
            gn = float(torch.nn.utils.clip_grad_norm_(params, cfg["clip_grad"]))
            assert np.isfinite(gn)
            opt.step(); sched.step()
            ep_l.append(float(loss.item()))
        ml = float(np.mean(ep_l))
        if l0 is None: l0 = ml
        l1 = ml
        print(f"  Refit epoch {ep+1:2d}/{epochs} | loss={ml:.5f} ({time.time()-t0:.0f}s)", flush=True)

    # Free dev arrays immediately before Phase A/B!
    del rgbs_dev, gts_dev, masks_dev, gt_t, mask_t, raw_orig, raw_flip
    model.eval()
    lora_sd = lu.extract_lora_state_dict(model)
    ckpt_path = OUT / "final_lora_v4.pt"
    torch.save({"lora_state_dict": lora_sd, "cfg": cfg, "stage2_params": dcv.STAGE2_PARAMS, "info": info}, ckpt_path)
    n_merged = lu.merge_lora_weights(model)
    print(f"Saved tiny LoRA adapter ({ckpt_path.stat().st_size/(1<<20):.2f} MB) & merged {n_merged} layers in-place! Loss {l0:.5f}->{l1:.5f}", flush=True)
    torch.cuda.empty_cache()

    s2_params = dcv.STAGE2_PARAMS

    def infer_v4_online(rgb_u8: np.ndarray):
        x_u8 = torch.from_numpy(rgb_u8).permute(2, 0, 1).to(device)
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
            res = model.infer(x_u8)
        with torch.inference_mode():
            d_m = res["depth"].float()
            K_pred = res["intrinsics"].float().squeeze(0)
            rgb_f32 = x_u8.float()[None] / 255.0
            d_fin, gate_t = dcv.apply_stage2_direct(d_m, rgb_f32, s2_params, use_gate=True)
        return d_m, d_fin, gate_t, rgb_f32, K_pred

    # ---- PHASE A: Online Streaming 654-Image SHA-256 Lock (ZERO TEST GT READ!) ----
    print("\n=== Phase A: Online Streaming 654-Image Prediction Lock (NO GT READ) ===", flush=True)
    lock_hasher = hashlib.sha256()
    merged_hasher = hashlib.sha256()
    gate_fracs = []
    fx_preds = []
    with h5py.File(DATA / "nyu_depth_v2_labeled.mat", "r") as mat_h5:
        for pos, idx in enumerate(test_ids):
            rgb = mat_h5["images"][int(idx)].transpose(2, 1, 0).copy()
            d_m, d_fin, gate_t, _, K_p = infer_v4_online(rgb)
            dm_np = d_m.squeeze().cpu().numpy().astype(np.float32)
            df_np = d_fin.squeeze().cpu().numpy().astype(np.float32)
            assert np.isfinite(dm_np).all() and (dm_np > 0).all()
            assert np.isfinite(df_np).all() and (df_np > 0).all()
            merged_hasher.update(dm_np.tobytes())
            lock_hasher.update(df_np.tobytes())
            gate_fracs.append(float((gate_t > 1e-4).float().mean().item()))
            fx_preds.append(float(K_p[0, 0].item()))
            if (pos + 1) % 150 == 0 or pos == 653:
                print(f"  Locked {pos+1}/654 ({time.time()-t0:.1f}s)", flush=True)

    fx_arr = np.array(fx_preds, dtype=np.float64)
    lock_rec = {
        "images": 654,
        "model": cfg["name"],
        "trainable_params": info["trainable_params"],
        "merged_layers": n_merged,
        "final_predictions_sha256": lock_hasher.hexdigest(),
        "merged_only_sha256": merged_hasher.hexdigest(),
        "lora_ckpt_sha256": sha256_file(ckpt_path),
        "mean_gate_active_fraction": float(np.mean(gate_fracs)),
        "predicted_fx_after_lora": {
            "mean": float(fx_arr.mean()), "std": float(fx_arr.std()),
            "median": float(np.median(fx_arr)), "p05": float(np.percentile(fx_arr, 5)),
            "p95": float(np.percentile(fx_arr, 95)),
        },
        "test_gt_read_before_lock": False,
    }
    (OUT / "test_predictions_v4_locked.json").write_text(json.dumps(lock_rec, indent=2))
    print(f"LOCKED 654 V4 final predictions SHA-256 = {lock_rec['final_predictions_sha256']} | pred_fx med={np.median(fx_arr):.1f}±{fx_arr.std():.1f} px", flush=True)

    # ---- PHASE B: Official 654-Image Scoring & Bit-Exact Hash Verification ----
    print("\n=== Phase B: Official 654-Image Scoring & Bit-Exact Verification ===", flush=True)
    v1_h5_path = V1 / "test_predictions.h5"
    has_v1 = v1_h5_path.exists()
    raw_model = None
    v1_h5 = None
    try:
        if has_v1:
            v1_h5 = h5py.File(v1_h5_path, "r")
            for req_key in ("index", "done", "raw", "refined"):
                if req_key not in v1_h5:
                    raise RuntimeError(f"Invalid v1 cache {v1_h5_path}: missing required dataset '{req_key}'.")
            cached_ids = v1_h5["index"][:].astype(int).reshape(-1)
            cached_done = v1_h5["done"][:].astype(bool).reshape(-1)
            if not np.array_equal(cached_ids, test_ids):
                raise RuntimeError(f"v1 cache index mismatch in {v1_h5_path}: does not match official 654-image test order.")
            if not bool(cached_done.all()):
                raise RuntimeError(f"Incomplete v1 cache {v1_h5_path}: only {int(cached_done.sum())}/{len(cached_done)} entries marked done.")
            methods = ["raw", "v1_bilinear", "v4_merged_only", "v4_naive_gf", "v4_ungated", "v4_final_full"]
        else:
            print(f"[INFO] Optional historical cache {v1_h5_path} not found; evaluating zero-shot Raw online and skipping v1_bilinear.", flush=True)
            raw_model = UniDepthV2.from_pretrained(str(WEIGHTS), local_files_only=True).to(device).eval()
            methods = ["raw", "v4_merged_only", "v4_naive_gf", "v4_ungated", "v4_final_full"]

        def infer_raw_online(rgb_u8: np.ndarray) -> np.ndarray:
            x_u8 = torch.from_numpy(rgb_u8).permute(2, 0, 1).to(device)
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
                res = raw_model.infer(x_u8)
            return res["depth"].float().squeeze().cpu().numpy().astype(np.float32)

        rows = {m: [] for m in methods}
        verify_hasher = hashlib.sha256()

        with h5py.File(DATA / "nyu_depth_v2_labeled.mat", "r") as mat_h5:
            ds_sc = mat_h5["scenes"]
            sc_vals = ds_sc[()].reshape(-1)
            scene_by_idx = {int(i): dcv.decode_chars(mat_h5[sc_vals[int(i)]][()]) for i in test_ids}

            for pos, idx in enumerate(test_ids):
                idx = int(idx)
                rgb = mat_h5["images"][idx].transpose(2, 1, 0).copy()
                gt = mat_h5["depths"][idx].T.copy()
                ctx = er_metrics.GTContext(gt, rgb)

                d_m, d_fin, _, rgb_f32, _ = infer_v4_online(rgb)
                with torch.inference_mode():
                    d_gf = torch.exp(fast.fast_guided_filter(rgb_f32, d_m.clamp_min(1e-6).log(), r=8, eps=1e-3, subsample=1))
                    d_ung, _ = dcv.apply_stage2_direct(d_m, rgb_f32, s2_params, use_gate=False)

                df_np = d_fin.squeeze().cpu().numpy().astype(np.float32)
                verify_hasher.update(df_np.tobytes())

                preds = {
                    "raw": v1_h5["raw"][pos].astype(np.float32) if has_v1 else infer_raw_online(rgb),
                    "v4_merged_only": d_m.squeeze().cpu().numpy().astype(np.float32),
                    "v4_naive_gf": d_gf.squeeze().cpu().numpy().astype(np.float32),
                    "v4_ungated": d_ung.squeeze().cpu().numpy().astype(np.float32),
                    "v4_final_full": df_np,
                }
                if has_v1:
                    preds["v1_bilinear"] = v1_h5["refined"][pos].astype(np.float32)
                for m_name in methods:
                    rec = ctx.evaluate(preds[m_name])
                    rec["position"] = int(pos); rec["index"] = int(idx)
                    rows[m_name].append(rec)

                if (pos + 1) % 150 == 0 or pos == 653:
                    print(f"  Scored {pos+1}/654 ({time.time()-t0:.1f}s)", flush=True)

        assert verify_hasher.hexdigest() == lock_rec["final_predictions_sha256"], "Phase B hash mismatch!"
        print("Verified Phase B matches Phase A lock SHA-256 bit-for-bit!", flush=True)

        summary = {m: avg_dict(r) for m, r in rows.items()}
        print("\n=== FINAL OFFICIAL 654-IMAGE TEST SUMMARY (V4 MERGED LORA + FAST STAGE 2) ===", flush=True)
        print(f"{'Method':18s} | {'AbsRel':>8s} | {'RMSE':>7s} | {'d1%':>6s} | {'BF1':>7s} | {'BandAR':>8s} | {'FlyPix':>7s} | {'FlatTex':>8s} | {'AlphaM':>7s}", flush=True)
        for m in methods:
            v = summary[m]
            print(f"{m:18s} | {v['absrel']:8.6f} | {v['rmse_m']:7.4f} | {v['delta1']*100:6.3f} | "
                  f"{v['boundary_f1']:7.4f} | {v['band_absrel']:8.5f} | {v['flying_pixel_ratio']:7.4f} | "
                  f"{v['flat_tex_grad']:8.5f} | {v['alpha_mae']:7.5f}", flush=True)

        contrasts = {}
        ref_key = "v1_bilinear" if has_v1 else "raw"
        ref_label = "v1" if has_v1 else "raw"
        for field in ("absrel", "rmse_m", "delta1", "boundary_f1", "band_absrel", "flying_pixel_ratio", "flat_tex_grad", "alpha_mae"):
            contrasts[f"v4_minus_{ref_label}::{field}"] = paired_scene_bootstrap(rows["v4_final_full"], rows[ref_key], scene_by_idx, field)
            contrasts[f"v4_minus_merged::{field}"] = paired_scene_bootstrap(rows["v4_final_full"], rows["v4_merged_only"], scene_by_idx, field)
            contrasts[f"v4_minus_naive_gf::{field}"] = paired_scene_bootstrap(rows["v4_final_full"], rows["v4_naive_gf"], scene_by_idx, field)

        # Export compact visual bundle (~65 MB for 13 key images including all archive/edge/3D/tex/app/failure scenes!)
        r_ref_by = {r["index"]: r for r in rows[ref_key]}
        r_fl_by = {r["index"]: r for r in rows["v4_final_full"]}
        r_gf_by = {r["index"]: r for r in rows["v4_naive_gf"]}
        bf1_rank = sorted([int(i) for i in test_ids],
                          key=lambda i: (r_fl_by[i]["boundary_f1"] - r_ref_by[i]["boundary_f1"])
                                        + (r_ref_by[i]["flying_pixel_ratio"] - r_fl_by[i]["flying_pixel_ratio"]), reverse=True)
        tex_rank = sorted([int(i) for i in test_ids],
                          key=lambda i: r_gf_by[i]["flat_tex_grad"] - r_fl_by[i]["flat_tex_grad"], reverse=True)
        extra_bf1 = [i for i in bf1_rank if i not in ARCHIVE_REP_INDICES][:2]
        extra_tex = [i for i in tex_rank if i not in ARCHIVE_REP_INDICES and i not in extra_bf1][:1]
        vis_ids = ARCHIVE_REP_INDICES + extra_bf1 + extra_tex

        pos_map = {int(i): p for p, i in enumerate(test_ids)}
        arr_keys = ("rgb", "gt", "raw", "v1_bilinear", "v4_merged_only", "v4_naive_gf", "v4_final_full", "gate") if has_v1 else ("rgb", "gt", "raw", "v4_merged_only", "v4_naive_gf", "v4_final_full", "gate")
        arrays = {k: [] for k in arr_keys}
        with h5py.File(DATA / "nyu_depth_v2_labeled.mat", "r") as mat_h5:
            for idx in vis_ids:
                pos = pos_map[idx]
                rgb = mat_h5["images"][idx].transpose(2, 1, 0).copy()
                gt = mat_h5["depths"][idx].T.copy().astype(np.float32)
                d_m, d_fin, gate_t, rgb_f32, _ = infer_v4_online(rgb)
                with torch.inference_mode():
                    d_gf = torch.exp(fast.fast_guided_filter(rgb_f32, d_m.clamp_min(1e-6).log(), r=8, eps=1e-3, subsample=1))
                arrays["rgb"].append(rgb)
                arrays["gt"].append(gt)
                arrays["raw"].append(v1_h5["raw"][pos].astype(np.float32) if has_v1 else infer_raw_online(rgb))
                if has_v1:
                    arrays["v1_bilinear"].append(v1_h5["refined"][pos].astype(np.float32))
                arrays["v4_merged_only"].append(d_m.squeeze().cpu().numpy().astype(np.float32))
                arrays["v4_naive_gf"].append(d_gf.squeeze().cpu().numpy().astype(np.float32))
                arrays["v4_final_full"].append(d_fin.squeeze().cpu().numpy().astype(np.float32))
                arrays["gate"].append(gate_t.squeeze().cpu().numpy().astype(np.float32))
    finally:
        if v1_h5 is not None:
            v1_h5.close()
        if raw_model is not None:
            del raw_model
            torch.cuda.empty_cache()

    bundle = {"nyu_index_0based": np.array(vis_ids, dtype=np.int64)}
    for k, v in arrays.items():
        bundle[k] = np.stack(v, axis=0)
    np.savez_compressed(OUT / "visual_bundle_v4.npz", **bundle)

    nyu959_rec = {m: next(r for r in rows[m] if r["index"] == 959) for m in methods}
    final_report = {
        "scope": "Official locked 654-image NYU test evaluation (V4 Merged Boundary-Preserving LoRA + Direct Fast Stage 2).",
        "elapsed_sec": float(time.time() - t0),
        "lock": lock_rec,
        "summary": summary,
        "nyu959": nyu959_rec,
        "contrasts": contrasts,
        "visual_bundle_indices": vis_ids,
        "visual_bundle_selection": {
            "archive_rep": ARCHIVE_REP_INDICES,
            "top_boundary_and_flying_gain": extra_bf1,
            "top_anti_texture_copy_gain": extra_tex,
        },
    }
    (OUT / "final_test_v4_summary.json").write_text(json.dumps(final_report, indent=2))
    (OUT / "final_test_v4_per_image.json").write_text(json.dumps(rows))
    print(f"FINAL LOCKED TEST V4 COMPLETE in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
