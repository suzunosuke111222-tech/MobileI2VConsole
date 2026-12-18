#!/usr/bin/env python3
"""Convert the official MobileI2V weights to ONNX for the Android app.

Inputs (all downloaded by the caller, see .github/workflows/android.yml):
  --official-repo   checkout of https://github.com/hustvl/MobileI2V
  --transformer     hybrid_371.pth            (hf: hustvl/MobileI2V)
  --ltx-vae         dir with config.json + diffusion_pytorch_model.safetensors
                    (hf: Lightricks/LTX-Video, subfolder vae)
  --turbo-vaed      Turbo-VAED-LTX.pth        (hf: hustvl/Turbo-VAED)
  --turbo-repo      checkout of https://github.com/hustvl/Turbo-VAED (reference decoder code)

Output directory layout (copy it 1:1 to the phone):
  models_manifest.json
  vae_encoder_{h}x{w}.onnx           + vae_encoder.bin       (shared weights)
  transformer_{T}x{h}x{w}.onnx       + transformer_fp32.bin
  transformer_{T}x{h}x{w}_int8.onnx  + transformer_int8.bin
  vae_decoder_{T}x{h}x{w}.onnx       + vae_decoder.bin

Every exported graph is run once through ONNX Runtime (CPU) and compared with
the PyTorch module it came from; the export fails if PSNR < --min-psnr.
No text encoder is exported: the released hybrid transformer has no
cross-attention (see README, "テキスト条件付け").
"""

from __future__ import annotations

import argparse
import json
import pathlib
import platform
import sys
import tempfile
import time

import numpy as np
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from mobilei2v_onnx import official, onnx_utils, spec, vae as vae_mod  # noqa: E402


def ort_session(path):
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])


def compare(name, ref, act, min_psnr, report):
    ref = np.asarray(ref)
    act = np.asarray(act)
    if ref.shape != act.shape:
        raise RuntimeError(f"{name}: shape {act.shape} != {ref.shape}")
    if not np.isfinite(act).all():
        raise RuntimeError(f"{name}: non-finite ONNX output")
    p = onnx_utils.psnr(ref, act)
    entry = {"psnr_db": None if p == float("inf") else round(p, 2),
             "max_abs_err": float(np.max(np.abs(ref - act)))}
    report[name] = entry
    print(f"  [check] {name}: {entry}", flush=True)
    if p < min_psnr:
        raise RuntimeError(f"{name}: PSNR {p:.2f} dB < {min_psnr}")
    return entry


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--official-repo", required=True)
    ap.add_argument("--transformer", required=True)
    ap.add_argument("--ltx-vae", required=True)
    ap.add_argument("--turbo-vaed", required=True)
    ap.add_argument("--turbo-repo", required=True, help="checkout of https://github.com/hustvl/Turbo-VAED")
    ap.add_argument("--output", required=True)
    ap.add_argument("--presets", default="256p,360p,480p,720p")
    ap.add_argument("--orientations", default="landscape,portrait")
    ap.add_argument("--frames", default="9,17")
    ap.add_argument("--int8", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--fp32-transformer", action=argparse.BooleanOptionalAction, default=True,
                    help="keep the fp32 transformer (needed for NNAPI)")
    ap.add_argument("--min-psnr", type=float, default=40.0)
    ap.add_argument("--seed", type=int, default=1234)
    args = ap.parse_args(argv)

    torch.manual_seed(args.seed)
    torch.set_grad_enabled(False)
    out = pathlib.Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    frames_list = [int(f) for f in args.frames.split(",")]
    for f in frames_list:
        if f not in spec.SUPPORTED_FRAME_COUNTS:
            raise SystemExit(f"frames {f} not in {spec.SUPPORTED_FRAME_COUNTS}")
    presets = spec.all_presets(args.presets.split(","), tuple(args.orientations.split(",")))
    report = {"checks": {}, "timing_s": {}}
    gen = torch.Generator().manual_seed(args.seed)

    # ---------------- models ----------------
    t0 = time.time()
    model, load_report = official.build_official_model(args.official_repo, args.transformer)
    report["transformer_load"] = load_report
    ltx = vae_mod.load_ltx_vae(args.ltx_vae)
    encoder = vae_mod.LtxEncoder(ltx).eval()
    decoder = vae_mod.load_turbo_reference(args.turbo_repo, args.turbo_vaed)
    report["vae_scaling_factor"] = encoder.scaling_factor
    report["timing_s"]["load"] = round(time.time() - t0, 1)

    blobs = {
        "vae_encoder": onnx_utils.SharedWeights(out / "vae_encoder.bin"),
        "vae_decoder": onnx_utils.SharedWeights(out / "vae_decoder.bin"),
    }
    if args.fp32_transformer:
        blobs["transformer_fp32"] = onnx_utils.SharedWeights(out / "transformer_fp32.bin")
    if args.int8:
        blobs["transformer_int8"] = onnx_utils.SharedWeights(out / "transformer_int8.bin")

    manifest = {
        "format": 1,
        "generator": "scripts/convert/export_all.py",
        "official_repo_commit": _git_head(args.official_repo),
        "latent_channels": spec.LATENT_CHANNELS,
        "spatial_compression": spec.SPATIAL_COMPRESSION,
        "temporal_compression": spec.TEMPORAL_COMPRESSION,
        "vae_scaling_factor": encoder.scaling_factor,
        "trained_frame_count": spec.TRAINED_FRAME_COUNT,
        "presets": [],
        "files": {},
    }
    done_encoders, done_decoders = set(), set()

    with tempfile.TemporaryDirectory(dir=out) as tmpdir:
        tmp = pathlib.Path(tmpdir)
        for p in presets:
            print(f"== preset {p.name} {p.orientation} latent {p.key}", flush=True)
            # ---- VAE encoder (per spatial size) ----
            enc_name = f"vae_encoder_{p.key}.onnx"
            if p.key not in done_encoders:
                img = torch.rand((1, 3, 1, p.pixel_h, p.pixel_w), generator=gen) * 2 - 1
                tmp_path = onnx_utils.export(encoder, (img,), tmp / enc_name, ["image"], ["latent_mean", "latent_std"])
                ref_mean, ref_std = encoder(img)
                sess = ort_session(tmp_path)
                m, s = sess.run(None, {"image": img.numpy()})
                compare(f"{enc_name}:mean", ref_mean.numpy(), m, args.min_psnr, report["checks"])
                compare(f"{enc_name}:std", ref_std.numpy(), s, args.min_psnr, report["checks"])
                del sess
                blobs["vae_encoder"].add_model(tmp_path, out / enc_name)
                onnx_utils.cleanup([tmp_path])
                done_encoders.add(p.key)

            entry = {"name": p.name, "orientation": p.orientation, "latent_h": p.latent_h, "latent_w": p.latent_w,
                     "pixel_h": p.pixel_h, "pixel_w": p.pixel_w, "out_h": p.out_h, "out_w": p.out_w,
                     "vae_encoder": enc_name, "frames": {}}

            for frames in frames_list:
                T = spec.latent_frames(frames)
                shape = (T, p.latent_h, p.latent_w)
                files = spec.model_filenames(p, frames)
                # ---- transformer ----
                tr = official.GenericMobileI2V(model, shape).eval()
                lat = torch.randn((1, spec.LATENT_CHANNELS, *shape), generator=gen)
                ts = torch.tensor([731.0])
                fs = torch.tensor([2.0])
                tr_tmp = onnx_utils.export(tr, (lat, ts, fs), tmp / files["transformer"],
                                           ["latent", "timestep", "flow_score"], ["velocity"])
                sess = ort_session(tr_tmp)
                checks = [(lat, ts, fs), (torch.randn_like(lat), torch.tensor([1000.0]), torch.tensor([0.0])),
                          (torch.randn_like(lat), torch.tensor([0.0]), torch.tensor([4.0]))]
                for i, (a, b, c) in enumerate(checks):
                    ref = tr(a, b, c).numpy()
                    got = sess.run(None, {"latent": a.numpy(), "timestep": b.numpy(), "flow_score": c.numpy()})[0]
                    compare(f"{files['transformer']}:{i}", ref, got, args.min_psnr, report["checks"])
                del sess
                fe = {}
                if args.int8:
                    q_name = spec.model_filenames(p, frames, "int8")["transformer"]
                    q_tmp = onnx_utils.quantize_int8(tr_tmp, tmp / q_name)
                    sess = ort_session(q_tmp)
                    a, b, c = checks[0]
                    ref = tr(a, b, c).numpy()
                    got = sess.run(None, {"latent": a.numpy(), "timestep": b.numpy(), "flow_score": c.numpy()})[0]
                    # int8 is lossy: recorded, gated only on finiteness + a loose floor.
                    compare(f"{q_name}:vs_fp32_torch", ref, got, 15.0, report["checks"])
                    del sess
                    blobs["transformer_int8"].add_model(q_tmp, out / q_name)
                    onnx_utils.cleanup([q_tmp, str(q_tmp) + ".data"])
                    fe["transformer_int8"] = q_name
                if args.fp32_transformer:
                    blobs["transformer_fp32"].add_model(tr_tmp, out / files["transformer"])
                    fe["transformer_fp32"] = files["transformer"]
                onnx_utils.cleanup([tr_tmp])
                del tr

                # ---- decoder (per T x h x w) ----
                dec_name = files["vae_decoder"]
                if dec_name not in done_decoders:
                    z = torch.randn((1, spec.LATENT_CHANNELS, *shape), generator=gen)
                    d_tmp = onnx_utils.export(decoder, (z,), tmp / dec_name, ["latent"], ["video"])
                    ref = decoder(z).numpy()
                    if ref.shape != (1, 3, frames, p.pixel_h, p.pixel_w):
                        raise RuntimeError(f"decoder output {ref.shape}")
                    sess = ort_session(d_tmp)
                    got = sess.run(None, {"latent": z.numpy()})[0]
                    compare(dec_name, ref, got, args.min_psnr, report["checks"])
                    del sess, ref, got
                    blobs["vae_decoder"].add_model(d_tmp, out / dec_name)
                    onnx_utils.cleanup([d_tmp])
                    done_decoders.add(dec_name)
                fe["vae_decoder"] = dec_name
                entry["frames"][str(frames)] = fe
            manifest["presets"].append(entry)

    for name, blob in blobs.items():
        size = blob.close()
        print(f"blob {blob.blob_path.name}: {size / 1e6:.1f} MB")
    for f in sorted(out.iterdir()):
        if f.is_file() and f.suffix in (".onnx", ".bin"):
            manifest["files"][f.name] = {"size": f.stat().st_size, "sha256": onnx_utils.file_sha256(f)}
    for f in manifest["files"]:
        if f.endswith(".onnx"):
            onnx_utils.check(out / f)
    manifest["export_report"] = report
    manifest["environment"] = {"python": platform.python_version(), "torch": torch.__version__,
                               "onnx": __import__("onnx").__version__,
                               "onnxruntime": __import__("onnxruntime").__version__,
                               "diffusers": __import__("diffusers").__version__}
    manifest["patches_applied_to_official_transformer"] = official.PATCHES
    (out / "models_manifest.json").write_text(json.dumps(manifest, indent=2))
    print("wrote", out / "models_manifest.json")


def _git_head(repo):
    import subprocess

    try:
        return subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return None


if __name__ == "__main__":
    main()
