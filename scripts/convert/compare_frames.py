#!/usr/bin/env python3
"""Compare two raw uint8 frame dumps (C# CLI vs Python reference)."""

import argparse
import json
import sys

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--min-psnr", type=float, default=40.0)
    args = ap.parse_args()
    a = np.fromfile(args.a, np.uint8).astype(np.float64)
    b = np.fromfile(args.b, np.uint8).astype(np.float64)
    if a.shape != b.shape:
        print(json.dumps({"ok": False, "error": f"size {a.size} != {b.size}"}))
        sys.exit(1)
    mse = float(np.mean((a - b) ** 2))
    p = 99.0 if mse == 0 else 10 * np.log10(255 ** 2 / mse)
    res = {"psnr_db": round(float(p), 2), "max_abs_diff": float(np.max(np.abs(a - b))),
           "pct_pixels_differ": round(float(np.mean(a != b)) * 100, 4), "ok": bool(p >= args.min_psnr)}
    print(json.dumps(res))
    sys.exit(0 if res["ok"] else 1)


if __name__ == "__main__":
    main()
