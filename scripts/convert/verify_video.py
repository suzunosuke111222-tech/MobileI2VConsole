#!/usr/bin/env python3
"""Check that a generated MP4 is a real image-conditioned video.

Decodes the file with ffmpeg (independent of the generator) and asserts:
  * expected frame count and resolution
  * frames are not constant / not all black
  * frame 0 resembles the conditioning image (PSNR vs input >= --min-first-psnr)
  * there is temporal change (mean |frame_i - frame_0| > --min-motion)
  * no single frame is wildly different from its neighbour (no garbage frames)
Prints a JSON summary; exit code 1 on failure.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import subprocess
import sys

import numpy as np


def probe(path):
    out = subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames",
                                   "-show_entries", "stream=width,height,nb_read_frames,codec_name",
                                   "-of", "json", str(path)], text=True)
    s = json.loads(out)["streams"][0]
    return int(s["width"]), int(s["height"]), int(s["nb_read_frames"]), s["codec_name"]


def decode(path, w, h):
    raw = subprocess.check_output(["ffmpeg", "-v", "error", "-i", str(path), "-f", "rawvideo",
                                   "-pix_fmt", "rgb24", "-"])
    return np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3)


def psnr(a, b):
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return 99.0 if mse == 0 else 10 * np.log10(255.0 ** 2 / mse)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--frames", type=int, required=True)
    ap.add_argument("--width", type=int, required=True)
    ap.add_argument("--height", type=int, required=True)
    ap.add_argument("--input-rgb", help="raw uint8 input at pixel size (pixel_h x pixel_w x 3)")
    ap.add_argument("--input-size", help="HxW of --input-rgb")
    ap.add_argument("--vae-ceiling", type=float,
                    help="PSNR of a static VAE round trip (run_pipeline meta). frame 0 must be within --max-gap dB of it")
    ap.add_argument("--max-gap", type=float, default=3.0)
    ap.add_argument("--min-vae-psnr", type=float, default=28.0,
                    help="LTX encoder + Turbo-VAED round trip must reach this (reference decoder: ~36 dB)")
    ap.add_argument("--min-first-psnr", type=float, default=12.0,
                    help="absolute floor: catches a first frame unrelated to the input")
    ap.add_argument("--min-motion", type=float, default=0.5)
    ap.add_argument("--json")
    args = ap.parse_args(argv)

    w, h, n, codec = probe(args.video)
    res = {"codec": codec, "width": w, "height": h, "frames": n}
    fails = []
    if (w, h) != (args.width, args.height):
        fails.append(f"resolution {w}x{h} != {args.width}x{args.height}")
    if n != args.frames:
        fails.append(f"frame count {n} != {args.frames}")
    v = decode(args.video, w, h)
    res["mean_luma"] = float(v.mean())
    res["frame_std_min"] = float(min(f.std() for f in v))
    if res["frame_std_min"] < 2.0:
        fails.append("a frame is (almost) constant")
    if res["mean_luma"] < 5.0:
        fails.append("video is black")
    diffs = [float(np.abs(v[i].astype(np.int16) - v[0].astype(np.int16)).mean()) for i in range(len(v))]
    steps = [float(np.abs(v[i].astype(np.int16) - v[i - 1].astype(np.int16)).mean()) for i in range(1, len(v))]
    res["mean_abs_diff_vs_first"] = [round(d, 3) for d in diffs]
    res["max_neighbour_diff"] = round(max(steps), 3) if steps else 0.0
    if len(v) > 1 and max(diffs) < args.min_motion:
        fails.append(f"no motion (max mean |f_i - f_0| = {max(diffs):.3f})")
    if steps and max(steps) > 60:
        fails.append("a frame differs from its neighbour by > 60 levels on average (garbage frame?)")
    if args.input_rgb:
        ih, iw = (int(s) for s in args.input_size.split("x"))
        inp = np.fromfile(args.input_rgb, np.uint8).reshape(ih, iw, 3)[:h, :w]
        res["first_frame_psnr_vs_input"] = round(psnr(v[0], inp), 2)
        res["last_frame_psnr_vs_input"] = round(psnr(v[-1], inp), 2)
        if res["first_frame_psnr_vs_input"] < args.min_first_psnr:
            fails.append(f"first frame does not match input (PSNR {res['first_frame_psnr_vs_input']})")
        if args.vae_ceiling is not None:
            res["vae_roundtrip_psnr_vs_input"] = args.vae_ceiling
            if args.vae_ceiling < args.min_vae_psnr:
                fails.append(f"VAE round trip only {args.vae_ceiling} dB (< {args.min_vae_psnr}): decoder/encoder mismatch")
            if res["first_frame_psnr_vs_input"] < args.vae_ceiling - args.max_gap:
                fails.append(f"first frame {res['first_frame_psnr_vs_input']} dB is > {args.max_gap} dB below the VAE round trip ({args.vae_ceiling} dB)")
    res["ok"] = not fails
    res["failures"] = fails
    txt = json.dumps(res, indent=2)
    print(txt)
    if args.json:
        pathlib.Path(args.json).write_text(txt)
    sys.exit(0 if not fails else 1)


if __name__ == "__main__":
    main()
