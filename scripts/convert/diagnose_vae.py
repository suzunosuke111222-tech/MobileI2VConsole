#!/usr/bin/env python3
"""VAE round-trip diagnostics (image -> latent -> image), PyTorch only.

Compares, on the same image:
  encoder posterior: mean vs sample
  decoder: LTX-Video VAE decoder (diffusers, what official inference_i2v.py
           uses by default) vs Turbo-VAED-LTX (official deployment decoder)
  latent convention: raw vs normalised with the VAE's latents_mean/std
Prints PSNRs + posterior std statistics and a base64 preview sheet.
"""

import argparse
import base64
import io
import json
import pathlib
import sys

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from mobilei2v_onnx import spec, vae as vae_mod  # noqa: E402
import run_pipeline  # noqa: E402


def psnr(a, b):
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return round(float(10 * np.log10(255 ** 2 / mse)), 2)


def to_u8(x):  # [1,3,F,H,W] -> first frame uint8 HxWx3
    return spec.to_uint8_frames(x.detach().numpy(), x.shape[3], x.shape[4])[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--official-repo", required=True)
    ap.add_argument("--ltx-vae", required=True)
    ap.add_argument("--turbo-vaed", required=True)
    ap.add_argument("--image", required=True)
    ap.add_argument("--preset", default="360p")
    args = ap.parse_args()
    torch.set_grad_enabled(False)
    torch.manual_seed(0)

    p = spec.preset(args.preset)
    rgb = run_pipeline.prepare_image(args.image, p)
    img = torch.from_numpy(spec.image_to_tensor(rgb))
    ltx = vae_mod.load_ltx_vae(args.ltx_vae)
    turbo = vae_mod.load_turbo_decoder(args.official_repo, args.turbo_vaed).eval()
    print("ltx config:", json.dumps({k: (v if not hasattr(v, "tolist") else None) for k, v in dict(ltx.config).items()}, default=str))

    dist = ltx.encode(img).latent_dist
    mean, std = dist.mean, dist.std
    sample = mean + std * torch.randn_like(std)
    report = {"posterior_std": {"min": float(std.min()), "mean": float(std.mean()), "max": float(std.max())},
              "latent_mean_abs": float(mean.abs().mean()), "latent_std_over_channels": float(mean.std())}
    lm = getattr(ltx, "latents_mean", None)
    ls = getattr(ltx, "latents_std", None)
    report["vae_latents_mean_std_buffers"] = None if lm is None else {
        "mean_abs": float(lm.abs().mean()), "std_mean": float(ls.mean())}

    T = 3
    shown = [rgb[: p.out_h, : p.out_w]]
    for zname, z in (("mean", mean), ("sample", sample)):
        zs = z.repeat(1, 1, T, 1, 1)
        variants = {"ltx_decoder": lambda q: ltx.decode(q).sample,
                    "turbo_raw": lambda q: turbo(q)}
        if lm is not None:
            variants["turbo_normalised"] = lambda q: turbo((q - lm.view(1, -1, 1, 1, 1)) / ls.view(1, -1, 1, 1, 1))
            variants["ltx_decoder_normalised_in"] = lambda q: ltx.decode((q - lm.view(1, -1, 1, 1, 1)) / ls.view(1, -1, 1, 1, 1)).sample
        for vname, fn in variants.items():
            try:
                out = to_u8(fn(zs))[: p.out_h, : p.out_w]
                report[f"{zname}/{vname}"] = psnr(out, rgb[: p.out_h, : p.out_w])
                if zname == "mean":
                    shown.append(out)
            except Exception as e:  # report, keep going
                report[f"{zname}/{vname}"] = f"error: {e}"
        print(json.dumps(report, indent=1), flush=True)
    sheet = Image.fromarray(np.concatenate(shown, axis=1))
    sheet.thumbnail((1600, 400))
    b = io.BytesIO()
    sheet.save(b, "JPEG", quality=85)
    print("VAE_SHEET_B64 " + base64.b64encode(b.getvalue()).decode())
    print("columns: input | " + " | ".join(k.split("/")[1] for k in report if k.startswith("mean/")))


if __name__ == "__main__":
    main()
