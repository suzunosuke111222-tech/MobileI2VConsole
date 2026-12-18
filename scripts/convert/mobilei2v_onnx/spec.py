"""Single source of truth for shapes, presets, RNG and sampling schedules.

Everything in this file is mirrored 1:1 by src/MobileI2V.Core (C#).  The CI
parity test (tools/MobileI2V.Cli + compare_frames.py) checks that both
implementations produce the same frames from the same ONNX models.

Facts taken from the official implementation (hustvl/MobileI2V @ 0063740):
  * VAE: LTX-Video VAE (AutoencoderKLLTXVideo), 128 latent channels,
    32x spatial / 8x temporal compression, scaling_factor 1.0
    (configs/mobilei2v_config/MobileI2V_300M_img512.yaml, Lightricks/LTX-Video vae/config.json).
  * frames = 8 * (latent_frames - 1) + 1  -> 9 frames = 2 latent frames, 17 = 3.
  * The released model was trained on 17 frames at 720x1280 (padded to 736x1280).
  * Sampler: scripts/inference_i2v.py -> diffusion/flow_euler_sampler.py
    FlowMatchEulerDiscreteScheduler(shift=3.0), default 30 steps, the first
    latent frame is overwritten by the image latent after every step.
  * Distilled 2-step schedule used by the official iOS demo
    (deployment/ios/MobileI2V/VideoPipeline.swift): timesteps [1000, 760],
    sigmas [1, 0.76, 0].
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

LATENT_CHANNELS = 128
SPATIAL_COMPRESSION = 32
TEMPORAL_COMPRESSION = 8
SUPPORTED_FRAME_COUNTS = (9, 17)  # 17 = training length, 9 = shorter clip (T=2)
TRAINED_FRAME_COUNT = 17


def latent_frames(frames: int) -> int:
    if frames < 1 or (frames - 1) % TEMPORAL_COMPRESSION:
        raise ValueError(f"frame count must be 1 + 8k, got {frames}")
    return (frames - 1) // TEMPORAL_COMPRESSION + 1


@dataclass(frozen=True)
class Preset:
    name: str          # e.g. "360p"
    orientation: str   # "landscape" | "portrait"
    latent_h: int
    latent_w: int
    out_h: int         # visible output (bottom rows cropped like the official 736->720 crop)
    out_w: int

    @property
    def pixel_h(self) -> int:
        return self.latent_h * SPATIAL_COMPRESSION

    @property
    def pixel_w(self) -> int:
        return self.latent_w * SPATIAL_COMPRESSION

    @property
    def key(self) -> str:
        return f"{self.latent_h}x{self.latent_w}"


# Landscape definitions: (latent_h, latent_w, out_h, out_w)
_LANDSCAPE = {
    "256p": (8, 14, 256, 448),
    "360p": (12, 20, 360, 640),
    "480p": (15, 27, 480, 864),
    "720p": (23, 40, 720, 1280),  # official: 736x1280 latent grid, cropped to 720
}


def preset(name: str, orientation: str = "landscape") -> Preset:
    lh, lw, oh, ow = _LANDSCAPE[name]
    if orientation == "landscape":
        return Preset(name, orientation, lh, lw, oh, ow)
    if orientation == "portrait":
        # Portrait: transpose the grid; crop columns instead of rows.
        return Preset(name, orientation, lw, lh, ow, oh)
    raise ValueError(orientation)


def all_presets(names=None, orientations=("landscape", "portrait")):
    names = names or list(_LANDSCAPE)
    return [preset(n, o) for n in names for o in orientations]


# --------------------------------------------------------------------------
# Deterministic RNG shared with C# (SplitMix64 + Box-Muller).
# --------------------------------------------------------------------------
_GOLDEN = np.uint64(0x9E3779B97F4A7C15)
_M1 = np.uint64(0xBF58476D1CE4E5B9)
_M2 = np.uint64(0x94D049BB133111EB)


class SplitMixNormal:
    def __init__(self, seed: int):
        self.state = np.uint64(seed & 0xFFFFFFFFFFFFFFFF)

    def _next_u64(self, n: int) -> np.ndarray:
        with np.errstate(over="ignore"):
            steps = np.arange(1, n + 1, dtype=np.uint64)
            z = self.state + steps * _GOLDEN
            self.state = self.state + np.uint64(n) * _GOLDEN
            z = (z ^ (z >> np.uint64(30))) * _M1
            z = (z ^ (z >> np.uint64(27))) * _M2
            z = z ^ (z >> np.uint64(31))
        return z

    def uniform(self, n: int) -> np.ndarray:
        """Doubles in [0, 1)."""
        return (self._next_u64(n) >> np.uint64(11)).astype(np.float64) * (1.0 / 9007199254740992.0)

    def normal(self, n: int) -> np.ndarray:
        pairs = (n + 1) // 2
        u = self.uniform(2 * pairs)
        u1 = 1.0 - u[0::2]          # (0, 1]
        u2 = u[1::2]
        r = np.sqrt(-2.0 * np.log(u1))
        theta = 2.0 * math.pi * u2
        out = np.empty(2 * pairs, dtype=np.float64)
        out[0::2] = r * np.cos(theta)
        out[1::2] = r * np.sin(theta)
        return out[:n].astype(np.float32)


# --------------------------------------------------------------------------
# Schedules.  Each returns (timesteps[N], sigmas[N+1]); update is
#   x <- x + (sigmas[i+1] - sigmas[i]) * v(x, timesteps[i])
# --------------------------------------------------------------------------
def flow_euler_official(steps: int, shift: float = 3.0, num_train_timesteps: int = 1000):
    """Re-implementation of diffusers FlowMatchEulerDiscreteScheduler(shift=3.0)
    .set_timesteps(steps) as used by the official sampler (no dynamic shifting).
    Verified against diffusers in CI (validate_sampling.py)."""
    if steps < 1:
        raise ValueError("steps >= 1")

    def shifted(s):
        return shift * s / (1.0 + (shift - 1.0) * s)

    sigma_max = shifted(1.0)
    sigma_min = shifted(1.0 / num_train_timesteps)
    t = np.linspace(sigma_max * num_train_timesteps, sigma_min * num_train_timesteps, steps, dtype=np.float64)
    s = shifted(t / num_train_timesteps).astype(np.float32)
    timesteps = s * np.float32(num_train_timesteps)  # diffusers: float32 sigmas * N
    sigmas = np.concatenate([s, np.zeros(1, np.float32)])
    return timesteps, sigmas


def distilled_two_step():
    return np.array([1000.0, 760.0], np.float32), np.array([1.0, 0.76, 0.0], np.float32)


def schedule(kind: str, steps: int):
    if kind == "flow_euler":
        return flow_euler_official(steps)
    if kind == "distilled2":
        return distilled_two_step()
    raise ValueError(kind)


def to_uint8_frames(video: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    """[1,3,F,H,W] in [-1,1] -> uint8 [F,out_h,out_w,3], same rounding as the
    official save_sample(): clamp(-1,1) -> (x+1)/2 -> *255 + 0.5 -> floor."""
    x = np.clip(video[0], -1.0, 1.0)
    x = (x + 1.0) / 2.0
    x = np.floor(np.clip(x * 255.0 + 0.5, 0, 255)).astype(np.uint8)
    x = x[:, :, :out_h, :out_w]
    return np.ascontiguousarray(x.transpose(1, 2, 3, 0))


def image_to_tensor(rgb: np.ndarray) -> np.ndarray:
    """uint8 [H,W,3] -> float32 [1,3,1,H,W] in [-1,1] (ToTensor + Normalize(0.5,0.5))."""
    x = rgb.astype(np.float32) / 255.0
    x = (x - 0.5) / 0.5
    return np.ascontiguousarray(x.transpose(2, 0, 1)[None, :, None])


def model_filenames(p: Preset, frames: int, quant: str = "fp32"):
    t = latent_frames(frames)
    q = "" if quant == "fp32" else f"_{quant}"
    return {
        "vae_encoder": f"vae_encoder_{p.key}.onnx",
        "transformer": f"transformer_{t}x{p.key}{q}.onnx",
        "vae_decoder": f"vae_decoder_{t}x{p.key}.onnx",
    }
