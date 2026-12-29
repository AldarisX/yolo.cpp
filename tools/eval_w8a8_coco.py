"""Evaluate C++ CPU FP32, W8A8 and all-INT8 CPU8 modes with COCOeval.

This uses the shipped yolocpp Python binding only as a thin caller of the C++ engine.
Run with the uv-managed experiment environment:
  PYTHONPATH=python uv run --no-project --python .venv-w8a8/Scripts/python.exe \
      tools/eval_w8a8_coco.py --limit 1000
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
from pathlib import Path
import random

from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from yolocpp import YOLO


def args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="models/yolov8n.pt")
    p.add_argument("--images", default=r"C:\Users\admin\AppData\Local\Temp\coco-val2017\val2017")
    p.add_argument("--annotations", default=r"C:\Users\admin\AppData\Local\Temp\coco-val2017\annotations\instances_val2017.json")
    p.add_argument("--limit", type=int, default=1000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--threads", type=int, default=16)
    p.add_argument("--out", default="")
    return p.parse_args()


def coco_metrics(coco, detections, image_ids):
    if not detections:
        return {"map": 0.0, "map50": 0.0, "map75": 0.0, "ar100": 0.0}
    with contextlib.redirect_stdout(io.StringIO()):
        out = coco.loadRes(detections)
        ev = COCOeval(coco, out, "bbox")
        ev.params.imgIds = image_ids
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
    s = ev.stats
    return {"map": float(s[0]), "map50": float(s[1]), "map75": float(s[2]), "ar100": float(s[8])}


def main():
    a = args()
    coco = COCO(a.annotations)
    names = sorted(p.name for p in Path(a.images).glob("*.jpg"))
    chosen = sorted(random.Random(a.seed).sample(names, min(a.limit, len(names))))
    paths = [Path(a.images) / n for n in chosen]
    id_of = {im["file_name"]: im["id"] for im in coco.dataset["images"]}
    cats = {i: c for i, c in enumerate(sorted(coco.dataset["categories"], key=lambda c: c["id"]))}
    image_ids = [id_of[n] for n in chosen]
    modes = [
        ("fp32", "cpu", "none"),
        ("w8a8", "cpu", "w8a8"),
        ("all_int8", "cpu8", "none"),
    ]
    out = {"model": a.model, "images": len(chosen), "results": {}}
    for name, backend, quant in modes:
        line = []
        engine = YOLO(a.model, backend=backend, threads=a.threads, quant=quant)
        for path in paths:
            res = engine(str(path), conf=0.001, iou=0.7, max_det=300)[0]
            if len(res) == 0:
                continue
            boxes = res.boxes.xyxy
            scores = res.boxes.conf
            cls = res.boxes.cls
            iid = id_of[Path(path).name]
            for box, score, ci in zip(boxes, scores, cls):
                x1, y1, x2, y2 = map(float, box)
                line.append({
                    "image_id": int(iid), "category_id": int(cats[int(ci)]["id"]),
                    "bbox": [x1, y1, max(0.0, x2 - x1), max(0.0, y2 - y1)],
                    "score": float(score),
                })
        metrics = coco_metrics(coco, line, image_ids)
        out["results"][name] = metrics
        print(name, json.dumps(metrics), flush=True)
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
