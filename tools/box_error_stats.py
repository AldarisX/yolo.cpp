import glob, json, math, os, sys
import numpy as np
from PIL import Image
import yolocpp

paths = sorted(glob.glob("images/*.png"))
configs = [
    ("cpu", dict(backend="cpu", device=-1)),
    ("vk_intel_fp32", dict(backend="vulkan", device=0)),
    ("vk_amd_fp32", dict(backend="vulkan", device=1)),
    ("vk_intel_fp16", dict(backend="vulkan", device=0, fp16=True)),
    ("vk_amd_fp16", dict(backend="vulkan", device=1, fp16=True)),
    ("hip_fp32", dict(backend="hip", device=-1)),
    ("hip_fp16", dict(backend="hip", device=-1, fp16=True)),
    ("onednn_fp32", dict(backend="onednn", device=-1)),
    ("onednn_fp16", dict(backend="onednn", device=-1, fp16=True)),
]
out = {}
for label, kw in configs:
    m = yolocpp.YOLO("models/best.pt", **kw)
    rows = []
    for p in paths:
        img = Image.open(p).convert("RGB")
        r = m.predict(img, conf=0.30, iou=0.7, imgsz=640)[0]
        dets = [(int(c), float(s), float(b[0]), float(b[1]), float(b[2]), float(b[3]))
                for c, s, b in zip(r.boxes.cls, r.boxes.conf, r.boxes.xyxy)]
        rows.append(dets)
    out[label] = rows
    del m
    print("done", label, flush=True)

def iou(a, b):
    x1 = max(a[2], b[2]); y1 = max(a[3], b[3]); x2 = min(a[4], b[4]); y2 = min(a[5], b[5])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    ua = (a[4]-a[2])*(a[5]-a[3]) + (b[4]-b[2])*(b[5]-b[3]) - inter
    return inter / ua if ua > 0 else 0.0

ref = out["cpu"]
summary = {}
for label, rows in out.items():
    if label == "cpu":
        continue
    edge_errs = []   # per matched box, max over 4 edges
    coord_errs = []  # all 4 edges of every matched box
    ious = []
    conf_errs = []
    unmatched_ref = 0
    unmatched_bak = 0
    for ra, rb in zip(ref, rows):
        used = set()
        for a in ra:
            best = -1; best_iou = 0.0
            for j, b in enumerate(rb):
                if j in used or b[0] != a[0]:
                    continue
                v = iou(a, b)
                if v > best_iou:
                    best_iou = v; best = j
            if best >= 0 and best_iou > 0.8:
                used.add(best)
                b = rb[best]
                d = [abs(a[2] - b[2]), abs(a[3] - b[3]), abs(a[4] - b[4]), abs(a[5] - b[5])]
                coord_errs.extend(d)
                edge_errs.append(max(d))
                ious.append(best_iou)
                conf_errs.append(abs(a[1] - b[1]))
            else:
                unmatched_ref += 1
        unmatched_bak += len(rb) - len(used)
    e = np.array(edge_errs, dtype=np.float64)
    c = np.array(coord_errs, dtype=np.float64)
    io = np.array(ious, dtype=np.float64)
    summary[label] = dict(
        matched_boxes=int(e.size), unmatched_cpu=unmatched_ref, unmatched_backend=unmatched_bak,
        mean_box_max_err=float(e.mean()) if e.size else 0.0,
        median_box_max_err=float(np.median(e)) if e.size else 0.0,
        p95_box_max_err=float(np.percentile(e, 95)) if e.size else 0.0,
        p99_box_max_err=float(np.percentile(e, 99)) if e.size else 0.0,
        max_box_err=float(e.max()) if e.size else 0.0,
        mean_coord_err=float(c.mean()) if c.size else 0.0,
        max_coord_err=float(c.max()) if c.size else 0.0,
        boxes_over_1px=int((e > 1.0).sum()), boxes_over_2px=int((e > 2.0).sum()),
        boxes_over_5px=int((e > 5.0).sum()), boxes_over_10px=int((e > 10.0).sum()),
        mean_iou=float(io.mean()) if io.size else 0.0, min_iou=float(io.min()) if io.size else 0.0,
        mean_conf_err=float(np.mean(conf_errs)) if conf_errs else 0.0,
        max_conf_err=float(np.max(conf_errs)) if conf_errs else 0.0,
    )
    print(label, json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in summary[label].items()}), flush=True)

json.dump(summary, open("build/box_error_stats.json", "w"), indent=1)
