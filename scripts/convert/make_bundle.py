#!/usr/bin/env python3
"""Make a smaller model set for the phone from a full export.

Graphs are tiny; the shared weight blobs (*.bin) are what costs space.  This
script keeps only the requested presets / frame counts / transformer precision,
copies (or hard-links) the needed files and rewrites models_manifest.json.

  python make_bundle.py --src out/models --dst bundle --presets 256p,360p,480p \
      --frames 9,17 --precision int8
"""

import argparse
import json
import os
import pathlib
import shutil


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--presets", default="")
    ap.add_argument("--orientations", default="landscape,portrait")
    ap.add_argument("--frames", default="")
    ap.add_argument("--precision", default="int8", choices=["int8", "fp32", "both"])
    args = ap.parse_args()
    src, dst = pathlib.Path(args.src), pathlib.Path(args.dst)
    dst.mkdir(parents=True, exist_ok=True)
    m = json.loads((src / "models_manifest.json").read_text())
    want_p = set(filter(None, args.presets.split(",")))
    want_o = set(filter(None, args.orientations.split(",")))
    want_f = set(filter(None, args.frames.split(",")))
    keep = set()
    presets = []
    for e in m["presets"]:
        if (want_p and e["name"] not in want_p) or e["orientation"] not in want_o:
            continue
        frames = {}
        for f, fe in e["frames"].items():
            if want_f and f not in want_f:
                continue
            fe = dict(fe)
            if args.precision == "int8":
                fe.pop("transformer_fp32", None)
            elif args.precision == "fp32":
                fe.pop("transformer_int8", None)
            if not (fe.get("transformer_fp32") or fe.get("transformer_int8")):
                continue
            frames[f] = fe
            keep.update(fe.values())
        if frames:
            e = dict(e, frames=frames)
            keep.add(e["vae_encoder"])
            presets.append(e)
    if not presets:
        raise SystemExit("nothing selected")
    blobs = set()
    for name in keep:
        stem = name
        if stem.startswith("transformer_"):
            blobs.add("transformer_int8.bin" if stem.endswith("_int8.onnx") else "transformer_fp32.bin")
        elif stem.startswith("vae_encoder_"):
            blobs.add("vae_encoder.bin")
        elif stem.startswith("vae_decoder_"):
            blobs.add("vae_decoder.bin")
    files = {}
    for name in sorted(keep | blobs):
        s, d = src / name, dst / name
        if d.exists():
            d.unlink()
        try:
            os.link(s, d)
        except OSError:
            shutil.copy2(s, d)
        files[name] = m["files"][name]
    m["presets"] = presets
    m["files"] = files
    (dst / "models_manifest.json").write_text(json.dumps(m, indent=2))
    total = sum(v["size"] for v in files.values())
    print(f"{len(files)} files, {total / 1e9:.2f} GB -> {dst}")


if __name__ == "__main__":
    main()
