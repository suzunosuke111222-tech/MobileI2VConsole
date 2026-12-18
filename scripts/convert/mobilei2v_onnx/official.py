"""Load the *official* MobileI2V transformer (hustvl/MobileI2V) and make it
exportable for arbitrary latent shapes.

Nothing in the official repository is copied or rewritten here: its modules
are imported directly from a checkout passed with --official-repo.  Only the
heavy, inference-irrelevant imports (mmcv registry, distributed logger) are
replaced by tiny stubs so that the model file can be imported on a CPU box.

Deviations needed for export are applied as *runtime patches* on a deep copy
of the official model and are all listed in PATCHES below.  validate_models.py
checks numerically that the patched copy equals the official forward at the
only shape the official code supports (3x23x40 latent = 17 frames @ 736x1280).
"""

from __future__ import annotations

import copy
import logging
import pathlib
import sys
import types

import torch
from torch import nn

PATCHES = [
    "Mobiledit.forward: hard-coded token count 2760 (=3*23*40) replaced by T*H*W",
    "LiteLA.forward: RoPE grid chosen from a fixed N->(t,h,w) table; replaced by the real (T,H,W)",
    "Attention.forward (2 global blocks): RoPE grid fixed to 3x23x40; replaced by the real (T,H,W)",
    "Attention.forward: removed `.half()` cast on attention weights (fp32 inference on CPU)",
    "GLUMBConv: 1x1 Conv2d layers expressed as nn.Linear (same weights) so int8 MatMul quantization covers them",
    "Unused caption path (y_embedder / attention_y_norm) skipped: the released hybrid has no cross-attention",
]

OFFICIAL_MODEL_KWARGS = dict(
    # configs/mobilei2v_config/MobileI2V_300M_img512.yaml + model_init_config()
    in_channels=128,
    pred_sigma=False,
    caption_channels=896,
    model_max_length=300,
    qk_norm=True,
    y_norm=True,
    y_norm_scale_factor=0.01,
    attn_type="linear",
    ffn_type="glumbconv",
    mlp_ratio=2.5,
    mlp_acts=["silu", "silu", None],
    use_pe=False,
    linear_head_dim=32,
    use_fp32_attention=True,
)

# Keys the official loader also drops/ignores (inference_i2v.py deletes pos_embed
# and loads with strict=False).
_IGNORABLE_MISSING_PREFIXES = ("pos_embed", "pos_embed_temporal")


def _pkg(name: str, path: pathlib.Path):
    mod = types.ModuleType(name)
    mod.__path__ = [str(path)]
    sys.modules[name] = mod
    return mod


class _Registry:
    def __init__(self):
        self.module_dict = {}

    def register_module(self, name=None, module=None, force=False):
        def deco(obj):
            self.module_dict[obj.__name__] = obj
            return obj

        return deco if module is None else deco(module)


_IMPORTED = {}


def import_official(repo: str | pathlib.Path):
    """Import official modules from a checkout of hustvl/MobileI2V."""
    if "mobiledit" in _IMPORTED:
        return _IMPORTED
    repo = pathlib.Path(repo).resolve()
    if not (repo / "diffusion/model/nets/mobiledit.py").is_file():
        raise FileNotFoundError(f"{repo} is not a hustvl/MobileI2V checkout")
    _pkg("diffusion", repo / "diffusion")
    _pkg("diffusion.model", repo / "diffusion/model")
    _pkg("diffusion.model.nets", repo / "diffusion/model/nets")
    _pkg("diffusion.utils", repo / "diffusion/utils")

    builder = types.ModuleType("diffusion.model.builder")
    builder.MODELS = _Registry()
    sys.modules["diffusion.model.builder"] = builder

    dist_utils = types.ModuleType("diffusion.utils.dist_utils")
    dist_utils.get_rank = lambda: 0
    sys.modules["diffusion.utils.dist_utils"] = dist_utils

    logger_mod = types.ModuleType("diffusion.utils.logger")
    logger_mod.get_root_logger = lambda *a, **k: logging.getLogger("mobilei2v.official")
    sys.modules["diffusion.utils.logger"] = logger_mod

    import importlib

    mobiledit = importlib.import_module("diffusion.model.nets.mobiledit")
    sana_blocks = importlib.import_module("diffusion.model.nets.sana_blocks")
    basic_modules = importlib.import_module("diffusion.model.nets.basic_modules")
    _IMPORTED.update(mobiledit=mobiledit, sana_blocks=sana_blocks, basic_modules=basic_modules, repo=repo)
    sys.path.insert(0, str(repo))  # for diffusion.flow_euler_sampler / deployment.coreml
    return _IMPORTED


def build_official_model(repo, checkpoint: str):
    mods = import_official(repo)
    model = mods["mobiledit"].Mobiledit_300M_P1_D16(**OFFICIAL_MODEL_KWARGS)
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    state = state.get("state_dict", state)
    state = {k: v for k, v in state.items() if k != "pos_embed"}  # as inference_i2v.py
    missing, unexpected = model.load_state_dict(state, strict=False)
    bad_missing = [k for k in missing if not k.startswith(_IGNORABLE_MISSING_PREFIXES)]
    if bad_missing:
        raise RuntimeError(f"checkpoint is missing weights: {bad_missing[:20]}")
    model.eval().float()
    report = {"missing_keys": list(missing), "unexpected_keys": list(unexpected),
              "num_params": sum(p.numel() for p in model.parameters())}
    return model, report


# --------------------------------------------------------------------------
# Patched attention forwards (copies of the official code; only the RoPE grid
# source and the fp16 cast differ, see PATCHES).
# --------------------------------------------------------------------------
def _litela_forward(self, x: torch.Tensor, mask=None, HW=None, block_id=None):
    B, N, C = x.shape
    T, H, W = self._thw
    assert N == T * H * W, (N, self._thw)
    qkv = self.qkv(x).reshape(B, N, 3, C)
    q, k, v = qkv.unbind(2)
    dtype = q.dtype
    q = self.q_norm(q).transpose(-1, -2)
    k = self.k_norm(k).transpose(-1, -2)
    v = v.transpose(-1, -2)
    q = q.reshape(B, C // self.dim, self.dim, N)
    k = k.reshape(B, C // self.dim, self.dim, N).transpose(-1, -2)
    v = v.reshape(B, C // self.dim, self.dim, N)
    q = q.transpose(-1, -2)
    pos_thw = self.position_getter(B, t=T, h=H, w=W, device=q.device)
    q = self.rope(q, pos_thw)
    k = self.rope(k, pos_thw)
    q = q.transpose(-1, -2)
    out = self.attn_matmul(q, k, v).to(dtype)
    out = out.view(B, C, N).permute(0, 2, 1)
    out = self.proj(out)
    # Official: `if torch.get_autocast_gpu_dtype() == torch.float16: clip` - that
    # default is float16 outside autocast, so the clip is always applied.
    out = out.clip(-65504, 65504)
    return out


def _attention_forward(self, x, HW=None):
    B, N, C = x.shape
    H = self.num_heads
    T, Hh, Ww = self._thw
    assert N == T * Hh * Ww, (N, self._thw)
    qkv = self.qkv(x).reshape(B, N, 3, C)
    q, k, v = qkv.unbind(2)
    q = self.q_norm(q)
    k = self.k_norm(k)
    q = q.reshape(B, N, H, C // H).permute(0, 2, 1, 3)
    k = k.reshape(B, N, H, C // H).permute(0, 2, 1, 3)
    v = v.reshape(B, N, H, C // H).permute(0, 2, 1, 3)
    pos_thw = self.position_getter(B, t=T, h=Hh, w=Ww, device=q.device)
    q = self.rope(q, pos_thw)
    k = self.rope(k, pos_thw)
    attn = (q @ k.transpose(-2, -1)) * self.scale
    attn = attn.softmax(dim=-1)
    attn = self.attn_drop(attn)  # official: .half() here
    x = (attn @ v).transpose(1, 2).reshape(B, N, C)
    x = self.proj(x)
    x = self.proj_drop(x)
    return x


class GLUMBConvAsLinear(nn.Module):
    """Official GLUMBConv with its 1x1 convs as Linear layers (identical math)."""

    def __init__(self, g: nn.Module):
        super().__init__()
        inv, dw, pt = g.inverted_conv, g.depth_conv, g.point_conv
        for name, layer, want_act in (("inverted", inv, nn.SiLU), ("depth", dw, None), ("point", pt, None)):
            if layer.norm is not None or layer.dropout is not None:
                raise ValueError(f"unexpected norm/dropout in GLUMBConv.{name}")
            if (want_act is None) != (layer.act is None) or (want_act and not isinstance(layer.act, want_act)):
                raise ValueError(f"unexpected activation in GLUMBConv.{name}: {layer.act}")
        if inv.conv.kernel_size != (1, 1) or pt.conv.kernel_size != (1, 1):
            raise ValueError("expected 1x1 inverted/point convs")
        self.inv = nn.Linear(inv.conv.in_channels, inv.conv.out_channels, bias=inv.conv.bias is not None)
        self.inv.weight.data.copy_(inv.conv.weight.data[:, :, 0, 0])
        if inv.conv.bias is not None:
            self.inv.bias.data.copy_(inv.conv.bias.data)
        self.inv_act = inv.act
        self.dw = dw.conv
        self.glu_act = g.glu_act
        self.pt = nn.Linear(pt.conv.in_channels, pt.conv.out_channels, bias=pt.conv.bias is not None)
        self.pt.weight.data.copy_(pt.conv.weight.data[:, :, 0, 0])
        if pt.conv.bias is not None:
            self.pt.bias.data.copy_(pt.conv.bias.data)

    def forward(self, x, H, W):
        B, N, C = x.shape
        h = self.inv_act(self.inv(x))                 # B,N,2Hd
        h = h.transpose(1, 2).reshape(B, -1, H, W)    # B,2Hd,H,W
        h = self.dw(h)
        a, gate = torch.chunk(h, 2, dim=1)
        h = a * self.glu_act(gate)
        h = h.flatten(2).transpose(1, 2)              # B,N,Hd
        return self.pt(h)


class GenericMobileI2V(nn.Module):
    """Shape-specialised, export-friendly copy of the official model.

    Inputs:  latent [1,128,T,h,w] float32, timestep [1] float32 (0..1000),
             flow_score [1] float32
    Output:  velocity [1,128,T,h,w] float32
    The conditioning mask (first latent frame = clean image) is built inside.
    """

    def __init__(self, official: nn.Module, latent_shape, linearize_ffn: bool = True):
        super().__init__()
        mods = _IMPORTED
        self.m = copy.deepcopy(official)
        self.latent_shape = tuple(int(v) for v in latent_shape)
        for blk in self.m.blocks:
            attn = blk.attn
            attn._thw = self.latent_shape
            if isinstance(attn, mods["sana_blocks"].LiteLA):
                attn.forward = types.MethodType(_litela_forward, attn)
            elif isinstance(attn, mods["sana_blocks"].Attention):
                attn.forward = types.MethodType(_attention_forward, attn)
            else:
                raise TypeError(type(attn))
            if linearize_ffn:
                blk.mlp = GLUMBConvAsLinear(blk.mlp)

    def forward(self, latent, timestep, flow_score):
        m = self.m
        T, H, W = self.latent_shape
        B = latent.shape[0]
        S = H * W
        N = T * S
        x = latent.permute(0, 2, 1, 3, 4).reshape(B * T, latent.shape[1], H, W)
        x = m.x_embedder(x)                                   # (B*T, S, D)
        x = x.reshape(B, N, x.shape[-1])
        cond_mask = torch.cat([torch.ones(B, S), torch.zeros(B, N - S)], dim=1).to(x.dtype)
        ts = timestep.to(x.dtype).unsqueeze(1).repeat(1, N)
        ts = torch.min(ts, (1.0 - cond_mask) * 1000) / 1000
        t = m.t_embedder(ts)
        t0 = m.t_block(t)
        fs = flow_score.to(x.dtype).unsqueeze(1).repeat(1, N)
        fs = m.flow_block(m.flow_embedder(fs))
        for block in m.blocks:
            x = block(x, None, t0, fs, None, H, W, T, S)
        x = m.final_layer(x, t)
        return m.unpatchify(x, T, H, W, T, H, W)


def official_reference_forward(official: nn.Module):
    """Return the official model with only the fp32 fix applied (for the
    3x23x40 equivalence test).  Signature is the official one:
    model(x, timestep, guide_image, y, cond_mask, flow_score, mask=None)."""
    mods = _IMPORTED
    ref = copy.deepcopy(official)
    for blk in ref.blocks:
        if isinstance(blk.attn, mods["sana_blocks"].Attention) and not isinstance(blk.attn, mods["sana_blocks"].LiteLA):
            blk.attn._thw = (3, 23, 40)
            blk.attn.forward = types.MethodType(_attention_forward, blk.attn)
    return ref
