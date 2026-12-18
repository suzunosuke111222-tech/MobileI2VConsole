#!/usr/bin/env python3
"""Image -> video with the exported ONNX models (same algorithm as the app).

This is the Python twin of src/MobileI2V.Core/I2VPipeline.cs.  It is used in
CI to (1) produce real videos from a real image and (2) give reference frames
for the C# parity test.

  python run_pipeline.py --models out/models --image in.png --preset 360p \
      --frames 17 --steps 30 --sampler flow_euler --seed 42 --out out/run360
"""

from __future__ import annotations

import argparse
import json
import pathlib
import subprocess
import sys
import time

import numpy as np
from PIL import Image

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from mobilei2v_onnx import spec  # noqa: E402


def prepare_image(path, p: spec.Preset, fit="cover") -> np.ndarray:
    """uint8 [pixel_h, pixel_w, 3]. cover = scale to fill + centre crop
    (app default); stretch = plain resize like the official script."""
    img = Image.open(path).convert("RGB")
    W, H = p.pixel_w, p.pixel_h
    if fit == "stretch":
        return np.asarray(img.resize((W, H), Image.BILINEAR))
    s = max(W / img.width, H / img.height)
    rw, rh = max(W, round(img.width * s)), max(H, round(img.height * s))
    img = img.resize((rw, rh), Image.BILINEAR)
    x0, y0 = (rw - W) // 2, (rh - H) // 2
    return np.asarray(img.crop((x0, y0, x0 + W, y0 + H)))


def load_manifest(models):
    return json.loads((pathlib.Path(models) / "models_manifest.json").read_text())


def find_preset(manifest, name, orientation):
    for e in manifest["presets"]:
        if e["name"] == name and e["orientation"] == orientation:
            return e
    raise SystemExit(f"preset {name}/{orientation} not in manifest")


def session(path, threads=0):
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    so.enable_cpu_mem_arena = False
    if threads:
        so.intra_op_num_threads = threads
    return ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])


def generate(models, entry, frames, rgb, seed, flow_score, sampler, steps, precision, log=print, roundtrip=False):
    models = pathlib.Path(models)
    fe = entry["frames"][str(frames)]
    T = spec.latent_frames(frames)
    h, w = entry["latent_h"], entry["latent_w"]
    rng = spec.SplitMixNormal(seed)
    timing = {}

    # 1. noise (official order: noise first, then the image latent)
    n = spec.LATENT_CHANNELS * T * h * w
    z = rng.normal(n).reshape(1, spec.LATENT_CHANNELS, T, h, w)

    # 2. VAE encode -> posterior sample
    t = time.time()
    enc = session(models / entry["vae_encoder"])
    mean, std = enc.run(None, {"image": spec.image_to_tensor(rgb)})
    del enc
    eps = rng.normal(mean.size).reshape(mean.shape)
    ref = (mean + std * eps).astype(np.float32)          # [1,128,1,h,w]
    timing["encode"] = time.time() - t
    z[:, :, :1] = ref

    # 3. denoise
    t = time.time()
    tr_file = fe["transformer_int8" if precision == "int8" else "transformer_fp32"]
    tr = session(models / tr_file)
    timesteps, sigmas = spec.schedule(sampler, steps)
    for i, ts in enumerate(timesteps):
        v = tr.run(None, {"latent": z, "timestep": np.array([ts], np.float32),
                          "flow_score": np.array([flow_score], np.float32)})[0]
        z = (z + (sigmas[i + 1] - sigmas[i]) * v).astype(np.float32)
        z[:, :, :1] = ref
        log(f"  step {i + 1}/{len(timesteps)} t={ts:.2f}")
    del tr
    timing["denoise"] = time.time() - t

    # 4. decode
    t = time.time()
    dec = session(models / fe["vae_decoder"])
    video = dec.run(None, {"latent": z})[0]
    del dec
    timing["decode"] = time.time() - t
    if not np.isfinite(video).all():
        raise RuntimeError("non-finite decoder output")
    frames = spec.to_uint8_frames(video, entry["out_h"], entry["out_w"])
    if roundtrip:
        # Diagnostic: decode a static latent (every frame = image latent).
        # Its first frame bounds how close frame 0 of any video can get to the
        # input (VAE encoder + Turbo-VAED loss only, no diffusion).
        dec = session(models / fe["vae_decoder"])
        static = np.repeat(ref, T, axis=2)
        rt = dec.run(None, {"latent": static})[0]
        del dec
        timing["roundtrip_frames"] = spec.to_uint8_frames(rt, entry["out_h"], entry["out_w"])
    return frames, z, timing


def write_mp4(frames_u8, path, fps=17):
    F, H, W, _ = frames_u8.shape
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", f"{W}x{H}", "-r", str(fps), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p",
           "-crf", "18", "-preset", "veryfast", str(path)]
    subprocess.run(cmd, input=frames_u8.tobytes(), check=True)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", required=True)
    ap.add_argument("--image")
    ap.add_argument("--raw-input", help="uint8 HxWx3 raw file already at pixel size (parity tests)")
    ap.add_argument("--preset", default="360p")
    ap.add_argument("--orientation", default="landscape")
    ap.add_argument("--fit", default="cover", choices=["cover", "stretch"])
    ap.add_argument("--frames", type=int, default=17)
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--sampler", default="flow_euler", choices=["flow_euler", "distilled2"])
    ap.add_argument("--flow-score", type=float, default=2.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--precision", default="fp32", choices=["fp32", "int8"])
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    manifest = load_manifest(args.models)
    entry = find_preset(manifest, args.preset, args.orientation)
    p = spec.Preset(entry["name"], entry["orientation"], entry["latent_h"], entry["latent_w"], entry["out_h"], entry["out_w"])
    if args.raw_input:
        rgb = np.fromfile(args.raw_input, np.uint8).reshape(p.pixel_h, p.pixel_w, 3)
    else:
        rgb = prepare_image(args.image, p, args.fit)
        rgb.tofile(out / "input.rgb")
    t0 = time.time()
    frames, z, timing = generate(args.models, entry, args.frames, rgb, args.seed, args.flow_score,
                                 args.sampler, args.steps, args.precision, roundtrip=True)
    rt = timing.pop("roundtrip_frames")
    rt[0].tofile(out / "roundtrip_frame0.rgb")
    inp = rgb[: frames.shape[1], : frames.shape[2]].astype(np.float64)
    def _psnr(a):
        mse = np.mean((a.astype(np.float64) - inp) ** 2)
        return round(float(99.0 if mse == 0 else 10 * np.log10(255.0 ** 2 / mse)), 2)
    vae_ceiling = _psnr(rt[0])
    # contact sheet: input | frame 0 | middle | last
    idx = [0, len(frames) // 2, len(frames) - 1]
    sheet = np.concatenate([rgb[: frames.shape[1], : frames.shape[2]]] + [frames[i] for i in idx], axis=1)
    Image.fromarray(sheet).save(out / "contact_sheet.jpg", quality=90)
    frames.tofile(out / "frames.rgb")
    np.save(out / "final_latent.npy", z)
    write_mp4(frames, out / "video.mp4")
    meta = vars(args) | {"out_h": int(frames.shape[1]), "out_w": int(frames.shape[2]),
                         "num_frames": int(frames.shape[0]), "pixel_h": p.pixel_h, "pixel_w": p.pixel_w,
                         "timing_s": {k: round(v, 2) for k, v in timing.items()},
                         "vae_roundtrip_psnr_vs_input": vae_ceiling,
                         "total_s": round(time.time() - t0, 2)}
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
