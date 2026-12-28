#!/usr/bin/env python3
"""Per-box error statistics of Vulkan fp16 against CPU fp32 on the 80-image set.

Usage: see tools/validate_issue1.py for the required PYTHONPATH / DLL environment.
YOLO_VK_F16_ACC=1 selects the legacy packed-half accumulation path.
"""
import glob
import os
import sys

import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
sys.path.insert(0, os.path.join(ROOT, "python"))
import yolocpp  # noqa: E402

paths = sorted(glob.glob("images/*.png"))
configs = [
    ("cpu", dict(backend="cpu", device=-1)),
    ("vk_intel_fp16", dict(backend="vulkan", device=0, fp16=True)),
    ("vk_amd_fp16", dict(backend="vulkan", device=1, fp16=True)),
]
out = {}
for label, kw in configs:
    m = yolocpp.YOLO("models/best.pt", **kw)
    rows = []
    for p in paths:
        img = Image.open(p).convert("RGB")
        r = m.predict(img, conf=0.30, iou=0.7, imgsz=640)[0]
        rows.append([(int(c), float(s), float(b[0]), float(b[1]), float(b[2]), float(b[3]))
                     for c, s, b in zip(r.boxes.cls, r.boxes.conf, r.boxes.xyxy)])
    out[label] = rows
    del m


def iou(a, b):
    x1 = max(a[2], b[2])
    y1 = max(a[3], b[3])
    x2 = min(a[4], b[4])
    y2 = min(a[5], b[5])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    ua = (a[4] - a[2]) * (a[5] - a[3]) + (b[4] - b[2]) * (b[5] - b[3]) - inter
    return inter / ua if ua > 0 else 0.0


ref = out["cpu"]
print("F16_ACC env:", os.environ.get("YOLO_VK_F16_ACC", "(default=fp32 accumulation)"))
for label in ("vk_intel_fp16", "vk_amd_fp16"):
    errs = []
    ious = []
    top = []
    for ii, (ra, rb) in enumerate(zip(ref, out[label])):
        used = set()
        for a in ra:
            best = -1
            bi = 0.0
            for j, b in enumerate(rb):
                if j in used or b[0] != a[0]:
                    continue
                v = iou(a, b)
                if v > bi:
                    bi = v
                    best = j
            if best >= 0 and bi > 0.8:
                used.add(best)
                b = rb[best]
                d = [abs(a[2] - b[2]), abs(a[3] - b[3]), abs(a[4] - b[4]), abs(a[5] - b[5])]
                e = max(d)
                errs.append(e)
                ious.append(bi)
                top.append((e, os.path.basename(paths[ii]), a[0], a[1], b[1],
                            [round(x, 2) for x in a[2:]], [round(x, 2) for x in b[2:]]))
    e = np.array(errs)
    print(label, "n", len(e), "mean", round(float(e.mean()), 4), "median", round(float(np.median(e)), 4),
          "p95", round(float(np.percentile(e, 95)), 4), "p99", round(float(np.percentile(e, 99)), 4),
          "max", round(float(e.max()), 4), ">1px", int((e > 1).sum()), "min_iou", round(float(min(ious)), 4))
    for row in sorted(top, reverse=True)[:5]:
        print("   top:", row)
