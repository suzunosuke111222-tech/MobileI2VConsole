#!/usr/bin/env python3
"""Numerical checks of the port against the official implementation.

1. sampling   : spec.flow_euler_official == diffusers FlowMatchEulerDiscreteScheduler(shift=3)
2. text       : official transformer output does not depend on the caption
                embedding y (=> Qwen2 text encoder can be dropped)
3. patch      : export-patched transformer == official forward at 3x23x40
                (the only latent grid the official code supports)
4. sampler    : official FlowEuler.sample (CFG 4.5, cond != uncond) == the
                app's loop (no CFG) with the patched model, 720p latent, 2 steps
5. onnx_loop  : same loop with the exported ONNX fp32 transformer (720p)
6. e2e        : full torch pipeline (diffusers LTX encoder + patched transformer
                + official Turbo-VAED decoder) vs ONNX pipeline frames at a
                small preset, same seed

Writes a JSON report; exits non-zero if a hard check fails.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from mobilei2v_onnx import official, onnx_utils, spec, vae as vae_mod  # noqa: E402
import run_pipeline  # noqa: E402


def stat(a, b):
    a = np.asarray(a, np.float64)
    b = np.asarray(b, np.float64)
    p = onnx_utils.psnr(a, b)
    return {"max_abs_err": float(np.max(np.abs(a - b))), "psnr_db": None if p == float("inf") else round(p, 2)}


def check_sampling():
    from diffusers import FlowMatchEulerDiscreteScheduler

    res = {}
    for n in (2, 4, 20, 30):
        sch = FlowMatchEulerDiscreteScheduler(shift=3.0)
        sch.set_timesteps(n)
        ts, sg = spec.flow_euler_official(n)
        dt = float(np.max(np.abs(sch.timesteps.numpy() - ts)))
        ds = float(np.max(np.abs(sch.sigmas.numpy() - sg)))
        # one step through diffusers vs our update rule
        x = torch.randn(1, 4, 2, 3, 3)
        v = torch.randn_like(x)
        ours = x + (float(sg[1]) - float(sg[0])) * v
        theirs = sch.step(v, sch.timesteps[0], x, return_dict=False)[0]
        res[str(n)] = {"timesteps_max_diff": dt, "sigmas_max_diff": ds,
                       "step_max_diff": float((ours - theirs).abs().max())}
        if dt > 1e-3 or ds > 1e-6 or res[str(n)]["step_max_diff"] > 1e-5:
            raise AssertionError(f"schedule mismatch for {n} steps: {res[str(n)]}")
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--official-repo", required=True)
    ap.add_argument("--transformer", required=True)
    ap.add_argument("--ltx-vae")
    ap.add_argument("--turbo-vaed")
    ap.add_argument("--turbo-repo")
    ap.add_argument("--models", help="exported ONNX dir (for checks 5-6)")
    ap.add_argument("--image", help="test image for check 6")
    ap.add_argument("--e2e-preset", default="256p")
    ap.add_argument("--e2e-frames", type=int, default=17)
    ap.add_argument("--e2e-steps", type=int, default=4)
    ap.add_argument("--report", required=True)
    args = ap.parse_args(argv)
    torch.set_grad_enabled(False)
    g = torch.Generator().manual_seed(0)
    report = {}

    report["sampling"] = check_sampling()
    print("sampling ok", flush=True)

    model, load_rep = official.build_official_model(args.official_repo, args.transformer)
    report["transformer_load"] = load_rep
    ref_model = official.official_reference_forward(model)
    T, H, W = 3, 23, 40
    N = T * H * W
    x = torch.randn(1, 128, T, H, W, generator=g)
    guide = x[:, :, :1].clone()
    ts = torch.tensor([731.0])
    fs = torch.tensor([2.0])
    cond_mask = torch.zeros(1, N)
    cond_mask[:, : H * W] = 1
    y1 = torch.randn(1, 1, 300, 896, generator=g)
    y2 = torch.randn(1, 1, 300, 896, generator=g) * 3

    out_y1 = ref_model(x, ts, guide, y1, cond_mask, fs, mask=None)
    out_y2 = ref_model(x, ts, guide, y2, cond_mask, fs, mask=None)
    report["text_independence"] = stat(out_y1, out_y2)
    if report["text_independence"]["max_abs_err"] > 1e-5:
        raise AssertionError(f"output depends on text embedding: {report['text_independence']}")
    print("text independence ok", flush=True)

    gen_model = official.GenericMobileI2V(model, (T, H, W)).eval()
    out_gen = gen_model(x, ts, fs)
    report["patch_equivalence_3x23x40"] = stat(out_y1, out_gen)
    if report["patch_equivalence_3x23x40"]["psnr_db"] is not None and report["patch_equivalence_3x23x40"]["psnr_db"] < 60:
        raise AssertionError(f"patched model differs from official: {report['patch_equivalence_3x23x40']}")
    print("patch equivalence ok", report["patch_equivalence_3x23x40"], flush=True)

    # 4. official sampler with CFG vs app loop
    import importlib

    flow_mod = importlib.import_module("diffusion.flow_euler_sampler")
    z0 = torch.randn(1, 128, T, H, W, generator=g)
    z0[:, :, :1] = guide
    solver = flow_mod.FlowEuler(ref_model, condition=y1, uncondition=y2, cfg_scale=4.5,
                                model_kwargs=dict(mask=None))
    official_out = solver.sample(z0.clone(), guide_image=guide, flow_score=fs, steps=2)
    timesteps, sigmas = spec.flow_euler_official(2)
    z = z0.clone()
    for i, t in enumerate(timesteps):
        v = gen_model(z, torch.tensor([float(t)]), fs)
        z = z + float(sigmas[i + 1] - sigmas[i]) * v
        z[:, :, :1] = guide
    report["sampler_vs_official_720p_2steps"] = stat(official_out, z)
    if report["sampler_vs_official_720p_2steps"]["psnr_db"] is not None and report["sampler_vs_official_720p_2steps"]["psnr_db"] < 50:
        raise AssertionError(f"sampler mismatch {report['sampler_vs_official_720p_2steps']}")
    print("sampler ok", report["sampler_vs_official_720p_2steps"], flush=True)

    if args.models:
        mdir = pathlib.Path(args.models)
        manifest = run_pipeline.load_manifest(mdir)
        e720 = next((e for e in manifest["presets"] if e["latent_h"] == 23 and e["latent_w"] == 40), None)
        if e720 and "17" in e720["frames"]:
            for prec in ("transformer_fp32", "transformer_int8"):
                fname = e720["frames"]["17"].get(prec)
                if not fname:
                    continue
                sess = run_pipeline.session(mdir / fname)
                zz = z0.numpy().copy()
                for i, t in enumerate(timesteps):
                    v = sess.run(None, {"latent": zz, "timestep": np.array([t], np.float32),
                                        "flow_score": fs.numpy()})[0]
                    zz = (zz + (sigmas[i + 1] - sigmas[i]) * v).astype(np.float32)
                    zz[:, :, :1] = guide.numpy()
                del sess
                report[f"onnx_loop_720p_{prec}_vs_official"] = stat(official_out, zz)
                print(prec, report[f"onnx_loop_720p_{prec}_vs_official"], flush=True)
            if report.get("onnx_loop_720p_transformer_fp32_vs_official", {}).get("psnr_db", 99) is not None and \
                    report.get("onnx_loop_720p_transformer_fp32_vs_official", {}).get("psnr_db", 99) < 40:
                raise AssertionError("ONNX fp32 loop deviates from official sampler")

        # 6. end to end torch vs onnx
        if args.image and args.ltx_vae and args.turbo_vaed and args.turbo_repo:
            entry = run_pipeline.find_preset(manifest, args.e2e_preset, "landscape")
            p = spec.Preset(entry["name"], "landscape", entry["latent_h"], entry["latent_w"], entry["out_h"], entry["out_w"])
            rgb = run_pipeline.prepare_image(args.image, p)
            seed, flow = 7, 2.0
            frames_onnx, z_onnx, _ = run_pipeline.generate(mdir, entry, args.e2e_frames, rgb, seed, flow,
                                                           "flow_euler", args.e2e_steps, "fp32", log=lambda *_: None)
            enc = vae_mod.LtxEncoder(vae_mod.load_ltx_vae(args.ltx_vae)).eval()
            dec = vae_mod.load_turbo_reference(args.turbo_repo, args.turbo_vaed)
            Tt = spec.latent_frames(args.e2e_frames)
            gm = official.GenericMobileI2V(model, (Tt, p.latent_h, p.latent_w)).eval()
            rng = spec.SplitMixNormal(seed)
            zt = torch.from_numpy(rng.normal(128 * Tt * p.latent_h * p.latent_w).reshape(1, 128, Tt, p.latent_h, p.latent_w))
            mean, std = enc(torch.from_numpy(spec.image_to_tensor(rgb)))
            eps = torch.from_numpy(rng.normal(mean.numel()).reshape(mean.shape))
            refl = mean + std * eps
            zt[:, :, :1] = refl
            ts_, sg_ = spec.flow_euler_official(args.e2e_steps)
            for i, t in enumerate(ts_):
                v = gm(zt, torch.tensor([float(t)]), torch.tensor([flow]))
                zt = zt + float(sg_[i + 1] - sg_[i]) * v
                zt[:, :, :1] = refl
            video = dec(zt).numpy()
            frames_torch = spec.to_uint8_frames(video, p.out_h, p.out_w)
            report["e2e_latent_torch_vs_onnx"] = stat(zt.numpy(), z_onnx)
            report["e2e_frames_torch_vs_onnx"] = stat(frames_torch.astype(np.float64), frames_onnx.astype(np.float64))
            print("e2e", report["e2e_frames_torch_vs_onnx"], flush=True)

    report["patches"] = official.PATCHES
    pathlib.Path(args.report).write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
