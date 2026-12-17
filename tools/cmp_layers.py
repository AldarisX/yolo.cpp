"""cmp_layers.py - pairwise cosine / max-abs diff over yolo.cpp --dump-layers directories."""
import glob
import os
import re
import sys

import numpy as np


def load(d):
    out = {}
    for p in glob.glob(os.path.join(d, "layer_*.f32")):
        i = int(re.search(r"layer_(\d+)\.f32$", os.path.basename(p)).group(1))
        out[i] = np.fromfile(p, dtype=np.float32)
    return out


a = load(sys.argv[1])
b = load(sys.argv[2])
tag = sys.argv[3] if len(sys.argv) > 3 else ""
print(f"{'layer':>5} {'n':>9} {'cos':>10} {'max|d|':>11} {'rms|d|':>11} {'max|a|':>9}")
worst_i, worst_cos = -1, 1.0
for i in sorted(a):
    if i not in b or a[i].size != b[i].size:
        print(f"{i:5d} size mismatch")
        continue
    x, y = a[i].astype(np.float64), b[i].astype(np.float64)
    d = x - y
    na, nb = np.linalg.norm(x), np.linalg.norm(y)
    cos = float(x @ y / (na * nb)) if na > 0 and nb > 0 else 0.0
    print(f"{i:5d} {x.size:9d} {cos:10.6f} {np.abs(d).max():11.3e} {np.sqrt((d*d).mean()):11.3e} "
          f"{np.abs(x).max():9.3f}")
    if cos < worst_cos:
        worst_cos, worst_i = cos, i
print(f"[{tag}] worst cos={worst_cos:.6f} at layer {worst_i}")
