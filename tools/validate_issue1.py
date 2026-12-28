#!/usr/bin/env python3
"""80-image cross-backend validation against the CPU fp32 reference.

Usage (from any directory):
    set PYTHONPATH=python
    set YOLO_CPP_DLL=build-multi\\Release\\yolocpp.dll
    set YOLO_CPP_DLL_DIRS=build-multi\\Release
    .venv-bench\\Scripts\\python.exe tools\\validate_issue1.py 0.30

Environment knobs of the backend under test (YOLO_VK_F16_ACC, YOLO_VK_SUBGROUP,
YOLO_CPU_WINO, ...) are inherited by the process and therefore affect the run.
Writes build/validate_issue1_conf<conf>.json.
"""
import glob
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
sys.path.insert(0, os.path.join(ROOT, "python"))

from PIL import Image  # noqa: E402
import yolocpp  # noqa: E402

paths = sorted(glob.glob("images/*.png"))
print("images:", len(paths), flush=True)
configs = [
    ("cpu", dict(backend="cpu", device=-1)),
    ("vk_intel_fp32", dict(backend="vulkan", device=0)),
    ("vk_amd_fp32", dict(backend="vulkan", device=1)),
    ("vk_intel_fp16", dict(backend="vulkan", device=0, fp16=True)),
    ("vk_amd_fp16", dict(backend="vulkan", device=1, fp16=True)),
]
conf = float(sys.argv[1]) if len(sys.argv) > 1 else 0.30
out = {}
for label, kw in configs:
    m = yolocpp.YOLO("models/best.pt", **kw)
    rows = []
    t0 = time.time()
    for p in paths:
        img = Image.open(p).convert("RGB")
        r = m.predict(img, conf=conf, iou=0.7, imgsz=640)[0]
        dets = sorted([(int(c), float(s), float(b[0]), float(b[1]), float(b[2]), float(b[3]))
                       for c, s, b in zip(r.boxes.cls, r.boxes.conf, r.boxes.xyxy)], key=lambda d: (-d[1], d[0]))
        rows.append(dets)
    out[label] = rows
    print(f"{label}: total_boxes={sum(len(r) for r in rows)} time={time.time()-t0:.1f}s "
          f"boxes/img={[len(r) for r in rows][:12]}...", flush=True)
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
summary = {}
for label, rows in out.items():
    if label == "cpu":
        continue
    mism = 0
    worst_conf = 0.0
    worst_box = 0.0
    missing = 0
    extra = 0
    for ra, rb in zip(ref, rows):
        used = set()
        ok = True
        for a in ra:
            best = -1
            best_iou = 0.0
            for j, b in enumerate(rb):
                if j in used or b[0] != a[0]:
                    continue
                v = iou(a, b)
                if v > best_iou:
                    best_iou = v
                    best = j
            if best >= 0 and best_iou > 0.8:
                used.add(best)
                b = rb[best]
                worst_conf = max(worst_conf, abs(a[1] - b[1]))
                worst_box = max(worst_box, max(abs(a[k] - b[k]) for k in (2, 3, 4, 5)))
            else:
                missing += 1
                ok = False
        extra += len(rb) - len(used)
        if not ok or len(rb) != len(ra):
            mism += 1
    summary[label] = dict(total_boxes=sum(len(r) for r in rows), images_with_count_or_missing_mismatch=mism,
                          missing=missing, extra=extra, worst_conf_diff=round(worst_conf, 5),
                          worst_box_diff_px=round(worst_box, 2))
    print(label, summary[label], flush=True)
json.dump({"conf": conf, "summary": summary, "counts": {k: [len(r) for r in v] for k, v in out.items()}},
          open(f"build/validate_issue1_conf{conf}.json", "w"), indent=1)
