"""Run all local models on images/ and report speed plus FP32-relative detection agreement.

There are no ground-truth labels for images/.  "Precision" below therefore means agreement
with the same model's CPU FP32 detections: same class and IoU >= 0.5, greedy by confidence.
It is not mAP.  Inference speed uses the C++ yolo_bench ABI, so it excludes Python image
decode and post-processing.
"""
from __future__ import annotations

import argparse
import glob
import gc
import json
import os
from pathlib import Path
import statistics

from yolocpp import YOLO


def iou(a, b):
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    iw, ih = x2 - x1, y2 - y1
    if iw <= 0 or ih <= 0:
        return 0.0
    inter = iw * ih
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def agreement(ref, cand, min_score, iou_thr=0.5):
    tp = fp = fn = 0
    matched_iou = []
    matched_score_delta = []
    for r_list, c_list in zip(ref, cand):
        r = [d for d in r_list if d[4] >= min_score]
        c = [d for d in c_list if d[4] >= min_score]
        used = [False] * len(r)
        for cd in sorted(c, key=lambda x: -x[4]):
            best = -1
            best_iou = 0.0
            for j, rd in enumerate(r):
                if used[j] or rd[5] != cd[5]:
                    continue
                v = iou(rd[:4], cd[:4])
                if v > best_iou:
                    best_iou, best = v, j
            if best >= 0 and best_iou >= iou_thr:
                used[best] = True
                tp += 1
                matched_iou.append(best_iou)
                matched_score_delta.append(abs(cd[4] - r[best][4]))
            else:
                fp += 1
        fn += used.count(False)
    precision = tp / (tp + fp) if tp + fp else (1.0 if fn == 0 else None)
    recall = tp / (tp + fn) if tp + fn else (1.0 if fp == 0 else None)
    return {
        "confidence_threshold": min_score,
        "reference_detections": tp + fn,
        "quant_detections": tp + fp,
        "true_positive": tp,
        "false_positive": fp,
        "false_negative": fn,
        "precision": None if precision is None else round(precision, 4),
        "recall": None if recall is None else round(recall, 4),
        "mean_matched_iou": round(statistics.mean(matched_iou), 4) if matched_iou else None,
        "mean_abs_score_delta": round(statistics.mean(matched_score_delta), 4) if matched_score_delta else None,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--models", default="models/*.pt")
    p.add_argument("--images", default="images")
    p.add_argument("--speed-samples", type=int, default=12)
    p.add_argument("--speed-reps", type=int, default=5)
    p.add_argument("--skip-speed", action="store_true")
    p.add_argument("--skip-accuracy", action="store_true")
    p.add_argument("--thresholds", default="0.25,0.05",
                   help="comma-separated confidence thresholds for FP32-relative agreement")
    p.add_argument("--out", default="")
    a = p.parse_args()
    model_paths = sorted(glob.glob(a.models))
    images = sorted(Path(a.images).glob("*.png"))
    if not images:
        raise SystemExit("no PNG images")
    speed_images = [images[i * len(images) // a.speed_samples] for i in range(a.speed_samples)]
    modes = [("fp32", "cpu", "none"), ("w8a8", "cpu", "w8a8"), ("all_int8", "cpu8", "none")]
    thresholds = [float(x) for x in a.thresholds.split(",") if x.strip()]
    report = {
        "note": "No GT labels exist for images/. Agreement is against same-model CPU FP32 detections.",
        "images": len(images),
        "speed_samples": len(speed_images),
        "models": {},
    }
    for mp in model_paths:
        name = Path(mp).stem
        entry = {"modes": {}}
        dets = {}
        for mode, backend, quant in modes:
            engine = YOLO(mp, backend=backend, threads=0, quant=quant)
            entry["modes"].setdefault(mode, {})
            all_dets = []
            if not a.skip_accuracy:
                for path in images:
                    r = engine(str(path), conf=0.001, iou=0.7, max_det=100)[0]
                    if len(r) == 0:
                        all_dets.append([])
                        continue
                    all_dets.append([
                        [float(v) for v in box] + [float(c), int(k)]
                        for box, c, k in zip(r.boxes.xyxy, r.boxes.conf, r.boxes.cls)
                    ])
                dets[mode] = all_dets
            if not a.skip_speed:
                times = [engine.bench(str(path), reps=a.speed_reps, warmup=1) for path in speed_images]
                entry["modes"][mode] = {"inference_ms_median": round(statistics.median(times), 3)}
                print(f"{name:10s} {mode:9s} {statistics.median(times):7.2f} ms", flush=True)
            del engine
            gc.collect()
        if not a.skip_accuracy:
            for mode in ("w8a8", "all_int8"):
                entry["modes"][mode]["agreement_vs_fp32"] = {
                    f"conf_{t:g}": agreement(dets["fp32"], dets[mode], t)
                    for t in thresholds
                }
        report["models"][name] = entry
        if not a.skip_speed:
            print(f"{name} fp32={entry['modes']['fp32']['inference_ms_median']} "
                  f"w8a8={entry['modes']['w8a8']['inference_ms_median']} "
                  f"all_int8={entry['modes']['all_int8']['inference_ms_median']}", flush=True)
    if a.out:
        Path(a.out).write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
