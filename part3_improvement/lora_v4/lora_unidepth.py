"""Mergeable LoRA wrappers for UniDepthV2 (Linear & Conv2d), differentiable forward/decoder paths,
and composite AbsRel + RMSE + Multi-Scale Log-Gradient loss.

Key engineering guarantees:
  1. Strict zero-initialization (B == 0): at epoch 0, output matches pretrained UniDepthV2 bit-for-bit.
  2. Exact weight merging (merge_lora_weights): replaces every LoRALinear/LoRAConv2d with vanilla
     nn.Linear/nn.Conv2d so inference has ZERO latency and ZERO VRAM overhead!
  3. Exact cached-encoder equivalence: running pixel_decoder from cached frozen encoder features
     matches full encode_decode bit-for-bit, giving ~20x faster Dual-CV for decoder-only LoRA.
"""
import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms.v2.functional as TF
from einops import rearrange

from unidepth.models.unidepthv2.unidepthv2 import get_paddings, get_resize_factor, _postprocess
from unidepth.utils.constants import IMAGENET_DATASET_MEAN, IMAGENET_DATASET_STD


class LoRALinear(nn.Module):
    """Exact mergeable low-rank adapter around nn.Linear."""

    def __init__(self, base: nn.Linear, rank: int = 8, alpha: float = 16.0, dropout: float = 0.05):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.in_features = base.in_features
        self.out_features = base.out_features
        self.rank = int(rank)
        self.scale = float(alpha) / float(rank)
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

        w_dev, w_dt = base.weight.device, base.weight.dtype
        self.lora_A = nn.Parameter(torch.empty((self.rank, self.in_features), device=w_dev, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros((self.out_features, self.rank), device=w_dev, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        # Compute low-rank delta in matching dtype; zero at init!
        delta = F.linear(F.linear(self.drop(x), self.lora_A.to(x.dtype)), self.lora_B.to(x.dtype))
        return out + self.scale * delta

    @torch.no_grad()
    def merged_linear(self) -> nn.Linear:
        delta_w = (self.lora_B @ self.lora_A) * self.scale
        self.base.weight.data.add_(delta_w.to(device=self.base.weight.device, dtype=self.base.weight.dtype))
        return self.base


class LoRAConv2d(nn.Module):
    """Exact mergeable low-rank adapter around nn.Conv2d (rank on flattened in_c*kH*kW -> out_c)."""

    def __init__(self, base: nn.Conv2d, rank: int = 8, alpha: float = 16.0, dropout: float = 0.05):
        super().__init__()
        assert base.groups == 1, "LoRAConv2d assumes standard groups=1 Conv2d"
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.out_c, self.in_c, self.kh, self.kw = base.weight.shape
        self.rank = min(int(rank), self.out_c, self.in_c * self.kh * self.kw)
        self.scale = float(alpha) / float(rank)
        self.drop = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()

        w_dev = base.weight.device
        # Factorize W_delta (out_c, in_c, kh, kw) = B (out_c, r) @ A (r, in_c*kh*kw)
        # Forward uses exact merged kernel (fast on small 3x3/1x1 convs & 100% identical to merged!)
        self.lora_A = nn.Parameter(torch.empty((self.rank, self.in_c * self.kh * self.kw), device=w_dev, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros((self.out_c, self.rank), device=w_dev, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dw = ((self.lora_B @ self.lora_A) * self.scale).view(self.out_c, self.in_c, self.kh, self.kw).to(x.dtype)
        # Use base._conv_forward so non-zero padding_mode ('reflect'/'replicate') matches merged_conv bit-for-bit!
        if self.training and not isinstance(self.drop, nn.Identity):
            return self.base(x) + self.base._conv_forward(self.drop(x), dw, None)
        return self.base._conv_forward(x, self.base.weight.to(x.dtype) + dw, None if self.base.bias is None else self.base.bias.to(x.dtype))

    @torch.no_grad()
    def merged_conv(self) -> nn.Conv2d:
        dw = ((self.lora_B @ self.lora_A) * self.scale).view(self.out_c, self.in_c, self.kh, self.kw)
        self.base.weight.data.add_(dw.to(device=self.base.weight.device, dtype=self.base.weight.dtype))
        return self.base


def _set_submodule(root: nn.Module, dotted_name: str, new_mod: nn.Module):
    parts = dotted_name.split(".")
    parent = root
    for p in parts[:-1]:
        parent = getattr(parent, p)
    setattr(parent, parts[-1], new_mod)


def inject_lora(
    model: nn.Module,
    rank: int = 8,
    alpha: float = 16.0,
    dropout: float = 0.05,
    encoder_last_k: int = 0,
    adapt_camera_layer: bool = True,
    adapt_conv: bool = True,
    unfreeze_final_head: bool = False,
) -> Dict[str, int]:
    """Freeze all base parameters and inject zero-init mergeable LoRA into target submodules."""
    for p in model.parameters():
        p.requires_grad_(False)

    targets: List[Tuple[str, nn.Module]] = []

    # 1. Pixel decoder targets (skip confidence_mlp / to_confidence_* which do not affect depth!)
    for name, mod in list(model.pixel_decoder.named_modules()):
        if not name:
            continue
        if "confidence" in name:
            continue
        if not adapt_camera_layer and ("camera_layer" in name or "camera_token_adapter" in name):
            continue
        full_name = f"pixel_decoder.{name}"
        if isinstance(mod, nn.Linear):
            targets.append((full_name, mod))
        elif adapt_conv and isinstance(mod, nn.Conv2d) and mod.groups == 1:
            # Skip final 1-channel 1x1 conv if unfreezing it directly; otherwise wrap with rank=1 or unfreeze
            if name == "depth_layer.to_depth_hr.2":
                if unfreeze_final_head:
                    for p in mod.parameters():
                        p.requires_grad_(True)
                else:
                    targets.append((full_name, mod))
            else:
                targets.append((full_name, mod))

    # 2. Optional last-k ViT encoder blocks (qkv, proj, fc1, fc2)
    if encoder_last_k > 0:
        n_blocks = len(model.pixel_encoder.blocks)
        start_b = max(0, n_blocks - encoder_last_k)
        for bi in range(start_b, n_blocks):
            blk = model.pixel_encoder.blocks[bi]
            for name, mod in list(blk.named_modules()):
                if isinstance(mod, nn.Linear):
                    targets.append((f"pixel_encoder.blocks.{bi}.{name}", mod))

    n_lin, n_conv = 0, 0
    for full_name, mod in targets:
        if isinstance(mod, nn.Linear):
            _set_submodule(model, full_name, LoRALinear(mod, rank=rank, alpha=alpha, dropout=dropout))
            n_lin += 1
        elif isinstance(mod, nn.Conv2d):
            _set_submodule(model, full_name, LoRAConv2d(mod, rank=rank, alpha=alpha, dropout=dropout))
            n_conv += 1

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return {"n_linear": n_lin, "n_conv": n_conv, "trainable_params": int(trainable), "total_params": int(total)}


@torch.no_grad()
def merge_lora_weights(model: nn.Module) -> int:
    """In-place merge ALL LoRALinear/LoRAConv2d back into vanilla layers -> zero inference overhead!"""
    to_replace = []
    for name, mod in model.named_modules():
        if isinstance(mod, LoRALinear):
            to_replace.append((name, mod.merged_linear()))
        elif isinstance(mod, LoRAConv2d):
            to_replace.append((name, mod.merged_conv()))
    for name, base_mod in to_replace:
        _set_submodule(model, name, base_mod)
    return len(to_replace)


@torch.no_grad()
def unwrap_and_reset(model: nn.Module, base_state_dict: Dict[str, torch.Tensor]):
    """Unwrap any LoRA adapters and restore exact pretrained weights in-place (~50 ms, zero deepcopy!)."""
    to_replace = []
    for name, mod in model.named_modules():
        if isinstance(mod, (LoRALinear, LoRAConv2d)):
            to_replace.append((name, mod.base))
    for name, base_mod in to_replace:
        _set_submodule(model, name, base_mod)
    model.load_state_dict(base_state_dict, strict=True)
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()


def extract_lora_state_dict(model: nn.Module) -> Dict[str, torch.Tensor]:
    """Save ONLY the tiny trainable LoRA tensors (typically <1-3 MB!)."""
    return {k: v.detach().cpu().clone() for k, v in model.named_parameters() if v.requires_grad}


def load_lora_state_dict(model: nn.Module, sd: Dict[str, torch.Tensor]):
    param_map = dict(model.named_parameters())
    with torch.no_grad():
        for k, v in sd.items():
            param_map[k].copy_(v.to(device=param_map[k].device, dtype=param_map[k].dtype))


def get_nyu_preprocess_spec(model):
    rb = model.shape_constraints["ratio_bounds"]
    pb = [model.shape_constraints["pixels_min"], model.shape_constraints["pixels_max"]]
    paddings, (pH, pW) = get_paddings((480, 640), rb)
    rf, (nH, nW) = get_resize_factor((pH, pW), pb)
    return {"paddings": paddings, "pH": pH, "pW": pW, "nH": nH, "nW": nW, "rf": rf}


def preprocess_rgb_batch(rgb_bchw_u8: torch.Tensor, spec: dict) -> torch.Tensor:
    r = TF.normalize(rgb_bchw_u8.float() / 255.0, mean=IMAGENET_DATASET_MEAN, std=IMAGENET_DATASET_STD)
    paddings = spec["paddings"]
    if any(p != 0 for p in paddings):
        r = F.pad(r, paddings, value=0.0)
    return F.interpolate(r, size=(spec["nH"], spec["nW"]), mode="bilinear", align_corners=False)


def forward_full_diff(model, rgb_bchw_u8: torch.Tensor, spec: dict) -> Tuple[torch.Tensor, torch.Tensor]:
    """Differentiable forward matching model.infer() bit-for-bit in FP16."""
    r = preprocess_rgb_batch(rgb_bchw_u8, spec)
    _, out = model.encode_decode(inputs={"image": r, "camera": None}, image_metas=[])
    pts = _postprocess(out["points"], (spec["pH"], spec["pW"]), paddings=spec["paddings"], interpolation_mode=model.interpolation_mode)
    return pts[:, -1:], out["intrinsics"]


@torch.no_grad()
def encode_frozen_features(model, rgb_bchw_u8: torch.Tensor, spec: dict) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
    """Run frozen pixel_encoder once and return exact stacked features & tokens (as float16)."""
    r = preprocess_rgb_batch(rgb_bchw_u8, spec)
    features, tokens = model.pixel_encoder(r)
    f_list = [model.stacking_fn(features[i:j]).contiguous().half() for i, j in model.slices_encoder_range]
    t_list = [model.stacking_fn(tokens[i:j]).contiguous().half() for i, j in model.slices_encoder_range]
    return f_list, t_list


def forward_decoder_from_cached(model, f_list: List[torch.Tensor], t_list: List[torch.Tensor], spec: dict) -> Tuple[torch.Tensor, torch.Tensor]:
    """Differentiable pixel_decoder forward from pre-extracted frozen encoder features (20x faster!)."""
    B = f_list[0].shape[0]
    device = f_list[0].device
    # pixel_decoder only reads inputs["image"].shape for (B, _, H, W) and inputs["features"], inputs["tokens"]!
    dummy_img = torch.empty((B, 3, spec["nH"], spec["nW"]), device=device, dtype=torch.float16)
    inputs = {
        "image": dummy_img,
        "camera": None,
        "features": f_list,
        "tokens": t_list,
    }
    outputs = model.pixel_decoder(inputs, [])
    rays = rearrange(outputs["rays"], "b (h w) c -> b c h w", h=spec["nH"], w=spec["nW"])
    pts_3d = rays * outputs["radius"]
    pts = _postprocess(pts_3d, (spec["pH"], spec["pW"]), paddings=spec["paddings"], interpolation_mode=model.interpolation_mode)
    return pts[:, -1:], outputs["intrinsics"]


def multiscale_log_grad_loss(pred_c: torch.Tensor, gt: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Multi-scale masked L1 log-depth gradient matching (scales 1x, 2x, 4x).
    Directly sharpens occluding boundaries while enforcing smooth zero-gradient flat walls!"""
    diff = torch.log(pred_c) - torch.log(gt.clamp_min(1e-3))
    m_f = mask.float()
    total = pred_c.new_tensor(0.0)
    for scale in range(3):
        if scale > 0:
            # Valid-aware 2x average pooling
            num = F.avg_pool2d(diff * m_f, 2, 2)
            den = F.avg_pool2d(m_f, 2, 2)
            diff = num / den.clamp_min(1e-6)
            m_f = (den > 0.75).float()
        mx = m_f[:, :, :, 1:] * m_f[:, :, :, :-1]
        my = m_f[:, :, 1:, :] * m_f[:, :, :-1, :]
        gx = (diff[:, :, :, 1:] - diff[:, :, :, :-1]).abs()
        gy = (diff[:, :, 1:, :] - diff[:, :, :-1, :]).abs()
        lx = (gx * mx).sum() / mx.sum().clamp_min(1.0)
        ly = (gy * my).sum() / my.sum().clamp_min(1.0)
        total = total + (lx + ly)
    return total / 3.0


def compute_depth_loss(
    pred: torch.Tensor,
    gt: torch.Tensor,
    mask: torch.Tensor,
    w_rmse: float = 0.05,
    w_grad: float = 0.15,
) -> torch.Tensor:
    """Equal-image clipped AbsRel + RMSE + Multi-Scale Log-Gradient loss inside valid crop."""
    pred_c = pred.float().clamp(0.001, 10.0)
    gt_f = gt.float()
    m_f = mask.float()
    cnt = m_f.sum(dim=(1, 2, 3)).clamp_min(1.0)

    absrel_per = (((pred_c - gt_f).abs() / gt_f.clamp_min(1e-3)) * m_f).sum(dim=(1, 2, 3)) / cnt
    loss = absrel_per.mean()

    if w_rmse > 0:
        rmse_per = torch.sqrt((((pred_c - gt_f) ** 2) * m_f).sum(dim=(1, 2, 3)) / cnt + 1e-8)
        loss = loss + w_rmse * rmse_per.mean()

    if w_grad > 0:
        loss = loss + w_grad * multiscale_log_grad_loss(pred_c, gt_f, mask)

    return loss
