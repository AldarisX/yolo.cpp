"""Vulkan FP16 vs Vulkan FP16+W8A8 detection agreement on images/.

images/ has no ground-truth labels.  These numbers measure agreement with the same model's
Vulkan FP16 detections (same class, IoU >= 0.5), not mAP.  Both engines use the C++ backend;
inference timing is measured separately with short, cooled CLI runs.
"""
from __future__ import annotations

import argparse
import glob
import gc
import json
from pathlib import Path
import sys

from yolocpp import YOLO

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench_w8a8_images import agreement


def collect(engine, images):
    out = []
    for path in images:
        r = engine(str(path), conf=0.001, iou=0.7, max_det=100)[0]
        if len(r) == 0:
            out.append([])
            continue
        out.append([
            [float(v) for v in box] + [float(c), int(k)]
            for box, c, k in zip(r.boxes.xyxy, r.boxes.conf, r.boxes.cls)
        ])
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--models", default="models/*.pt")
    p.add_argument("--images", default="images")
    p.add_argument("--thresholds", default="0.5,0.25")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--out", default="")
    a = p.parse_args()
    images = sorted(Path(a.images).glob("*.png"))
    if a.limit:
        images = images[:a.limit]
    if not images:
        raise SystemExit("no images")
    thresholds = [float(x) for x in a.thresholds.split(",") if x.strip()]
    report = {
        "note": "No GT labels exist. Agreement is against the same model's Vulkan FP16 detections; not mAP.",
        "images": len(images),
        "models": {},
    }
    for mp in sorted(glob.glob(a.models)):
        name = Path(mp).stem
        info = {"modes": {}}
        dets = {}
        for mode, quant in (("fp16", "none"), ("w8a8", "w8a8")):
            engine = YOLO(mp, backend="vulkan", device=0, fp16=True, quant=quant)
            dets[mode] = collect(engine, images)
            del engine
            gc.collect()
        info["modes"]["w8a8"] = {}
        for t in thresholds:
            agree = info["modes"]["w8a8"].setdefault("agreement_vs_fp16", {})
            agree[f"conf_{t:g}"] = agreement(dets["fp16"], dets["w8a8"], t)
        report["models"][name] = info
        for t in thresholds:
            r = info["modes"]["w8a8"]["agreement_vs_fp16"][f"conf_{t:g}"]
            print(f"{name:10s} conf={t:g} ref={r['reference_detections']} q={r['quant_detections']} "
                  f"P={r['precision']} R={r['recall']}", flush=True)
    if a.out:
        Path(a.out).write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
