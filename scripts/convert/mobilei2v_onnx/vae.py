"""VAE parts.

* Encoder: LTX-Video VAE encoder (diffusers AutoencoderKLLTXVideo), exactly the
  model the official config points at (vae_type video-vae, Lightricks/LTX-Video
  `vae/`).  Official vae_encode(): z = latent_dist.sample() * scaling_factor.
  The ONNX graph returns the posterior mean and std (both already multiplied
  by scaling_factor) so that the app can draw the sample with its own seeded
  RNG: z = mean + std * eps  (identical to DiagonalGaussianDistribution.sample).

* Decoder: Turbo-VAED-LTX decoder from the official repository
  (deployment/coreml/vae.py + turbo_vae.json, loaded with the official
  deployment/coreml/export.py:load_vae).  Official decode uses latent /
  scaling_factor with scaling_factor 1.0 -> no extra scaling.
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


def load_turbo_decoder(official_repo: str, checkpoint: str):
    repo = pathlib.Path(official_repo).resolve()
    import sys

    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    from deployment.coreml.export import load_vae  # official loader (strict=True)

    config = repo / "deployment/coreml/turbo_vae.json"
    return load_vae(config, checkpoint)
