"""VAE parts.

* Encoder: LTX-Video VAE encoder (diffusers AutoencoderKLLTXVideo), exactly the
  model the official config points at (vae_type video-vae, Lightricks/LTX-Video
  `vae/`).  Official vae_encode(): z = latent_dist.sample() * scaling_factor.
  The ONNX graph returns the posterior mean and std (both already multiplied
  by scaling_factor) so that the app can draw the sample with its own seeded
  RNG: z = mean + std * eps  (identical to DiagonalGaussianDistribution.sample).

* Decoder: Turbo-VAED-LTX, using the reference implementation from
  hustvl/Turbo-VAED (diffusers_vae/.../autoencoder_kl_turbo_vaed.py, the
  code the checkpoint was trained with; same usage as its
  validation_videos.py: raw LTX latents -> decoder).  Official decode uses
  latent / scaling_factor with scaling_factor 1.0 -> no extra scaling.

  NOTE: MobileI2V's deployment/coreml/vae.py re-implementation is NOT used:
  CI diagnostics (diagnose_vae.py) showed it reconstructs far worse
  (~18-21 dB vs ~37 dB for the LTX decoder) - its 3D upsampler channel order
  and final normalisation (variance vs RMS) differ from the reference.
"""

from __future__ import annotations

import pathlib

import torch
from torch import nn


def load_ltx_vae(path: str):
    from diffusers import AutoencoderKLLTXVideo

    vae = AutoencoderKLLTXVideo.from_pretrained(path, torch_dtype=torch.float32).eval()
    return vae


class LtxEncoder(nn.Module):
    def __init__(self, vae):
        super().__init__()
        self.vae = vae
        sf = getattr(vae.config, "scaling_factor", None)
        self.scaling_factor = float(sf) if sf else 0.41407  # same fallback as official builder.py

    def forward(self, image):  # [1,3,1,H,W] in [-1,1]
        dist = self.vae.encode(image).latent_dist
        return dist.mean * self.scaling_factor, dist.std * self.scaling_factor


class TurboDecoder(nn.Module):
    """latent [1,128,T,h,w] -> video [1,3,F,H,W]"""

    def __init__(self, decoder):
        super().__init__()
        self.decoder = decoder
        self.latent_channels = 128

    def forward(self, latents):
        return self.decoder(latents, None)


def load_turbo_reference(turbo_repo: str, checkpoint: str):
    """Load TurboVAEDDecoder3d from a hustvl/Turbo-VAED checkout.

    The file uses package-relative imports into its diffusers fork; those
    modules (activations, normalization, ...) are taken from the installed
    diffusers instead, by rewriting the import lines only."""
    import importlib.util
    import json
    import re
    import sys
    import types

    repo = pathlib.Path(turbo_repo).resolve()
    src_path = repo / "diffusers_vae/src/diffusers/models/autoencoders/autoencoder_kl_turbo_vaed.py"
    src = src_path.read_text()
    src = re.sub(r"^from \.\.\.", "from diffusers.", src, flags=re.M)
    src = re.sub(r"^from \.\.", "from diffusers.models.", src, flags=re.M)
    src = re.sub(r"^from \.vae ", "from diffusers.models.autoencoders.vae ", src, flags=re.M)
    mod = types.ModuleType("turbo_vaed_reference")
    mod.__file__ = str(src_path)
    exec(compile(src, str(src_path), "exec"), mod.__dict__)
    sys.modules["turbo_vaed_reference"] = mod

    cfg = json.loads((repo / "configs/Turbo-VAED-LTX.json").read_text())
    cfg = {k: v for k, v in cfg.items() if not k.startswith("_")}
    model = mod.AutoencoderKLTurboVAED(**cfg)
    weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
    weights = weights.get("Turbo-VAED-LTX", weights)
    weights = {k: v for k, v in weights.items()
               if k not in {"latents_mean", "latents_std"} and not k.startswith("aligned_feature_projection_heads.")}
    if all(k.startswith("decoder.") for k in weights):
        weights = {k[len("decoder."):]: v for k, v in weights.items()}
    missing, unexpected = model.decoder.load_state_dict(weights, strict=False)
    if missing or unexpected:
        raise RuntimeError(f"Turbo-VAED weights do not match the reference decoder: missing={missing[:10]} unexpected={unexpected[:10]}")
    return TurboDecoder(model.decoder.eval()).eval()


def load_turbo_decoder(official_repo: str, checkpoint: str):
    """(Not used for export) MobileI2V deployment/coreml re-implementation."""
    repo = pathlib.Path(official_repo).resolve()
    import sys

    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    from deployment.coreml.export import load_vae  # official loader (strict=True)

    config = repo / "deployment/coreml/turbo_vae.json"
    return load_vae(config, checkpoint)
