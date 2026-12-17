"""compare_layers.py - compare yolo.cpp layer dumps against official ultralytics activations.

Layout:
  --ours DIR   layer_<N>.f32   (raw float32, produced by `yolo --dump-layers`)
  --ref  DIR   model_<N>.npy   (produced by tools/ref_dump.py --npy-dir)

Prints cosine similarity / max abs difference per layer; exits non-zero when any layer
falls below the threshold.  Layers whose element count differs (e.g. Detect: yolo.cpp
dumps the last head tensor while ultralytics reports the decoded (1,84,8400) tensor)
are reported as skipped instead of failing.
"""
import argparse
import glob
import json
import os
import re
import sys

import numpy as np


def index_of(path, pattern):
    m = re.search(pattern, os.path.basename(path))
    return int(m.group(1)) if m else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ours", required=True)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--threshold", type=float, default=0.999)
    ap.add_argument("--json", default="")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    ours = {}
    for p in glob.glob(os.path.join(args.ours, "layer_*.f32")):
        i = index_of(p, r"layer_(\d+)\.f32$")
        if i is not None:
            ours[i] = p
    ref = {}
    for p in glob.glob(os.path.join(args.ref, "model_*.npy")):
        i = index_of(p, r"model_(\d+)\.npy$")
        if i is not None:
            ref[i] = p

    rows, fails, skipped, missing = [], [], [], []
    for i in sorted(ours):
        if i not in ref:
            missing.append(i)
            continue
        r = np.load(ref[i])
        a = np.fromfile(ours[i], dtype=np.float32)
        if a.size != r.size:
            skipped.append((i, "%d vs %d elements" % (a.size, r.size)))
            continue
        a = a.reshape(r.shape).ravel().astype(np.float64)
        b = r.ravel().astype(np.float64)
        na, nb = float(a @ a), float(b @ b)
        cos = float(a @ b / np.sqrt(na * nb)) if na > 0 and nb > 0 else 0.0
        maxd = float(np.abs(a - b).max())
        rows.append((i, cos, maxd, list(r.shape)))
        if cos < args.threshold:
            fails.append((i, cos, maxd, "cos"))

    if not args.quiet:
        print("%-6s %-20s %-13s %-12s" % ("layer", "shape", "cos", "max|diff|"))
        for i, cos, maxd, shape in rows:
            flag = "" if cos >= args.threshold else "   <-- FAIL"
            print("%-6d %-20s %-13.8f %-12.3e%s" % (i, str(shape), cos, maxd, flag))

    for i, why in skipped:
        print("skipped layer %d: %s (different output form, not compared)" % (i, why))
    print("\ncompared %d layers: %d ok, %d below threshold (%.6f), %d skipped, %d missing ref"
          % (len(rows), len(rows) - len(fails), len(fails), args.threshold, len(skipped), len(missing)))
    for f in fails[:10]:
        print("  FAIL layer %d: %s (cos=%.6f, max|d|=%.3e)" % (f[0], f[3], f[1], f[2]))

    if args.json:
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump({"threshold": args.threshold,
                       "rows": [{"layer": i, "cos": c, "max_abs_diff": d, "shape": s} for i, c, d, s in rows],
                       "skipped": [{"layer": i, "reason": w} for i, w in skipped]}, fh, indent=1)
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
