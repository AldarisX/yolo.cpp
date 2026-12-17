"""official_dets.py - dump official ultralytics detections as JSON (same format as `yolo --json`).

usage:
  python official_dets.py --model yolov8n.pt --image in.jpg --out build/ref_dets.json
"""
import argparse
import json

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--image", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--iou", type=float, default=0.45)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    from ultralytics import YOLO

    model = YOLO(args.model)
    r = model.predict(args.image, imgsz=args.imgsz, conf=args.conf, iou=args.iou, device=args.device, verbose=False)[0]
    dets = []
    if r.boxes is not None and len(r.boxes) > 0:
        xy = r.boxes.xyxy.cpu().numpy()
        cf = r.boxes.conf.cpu().numpy()
        cl = r.boxes.cls.cpu().numpy().astype(int)
        for i in range(len(xy)):
            dets.append({
                "cls": int(cl[i]),
                "name": r.names[int(cl[i])],
                "score": float(cf[i]),
                "x1": float(xy[i][0]), "y1": float(xy[i][1]),
                "x2": float(xy[i][2]), "y2": float(xy[i][3]),
            })
    h, w = r.orig_shape
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"model": args.model, "width": int(w), "height": int(h), "detections": dets}, f, indent=1)
    print(f"wrote {args.out}: {len(dets)} detections")


if __name__ == "__main__":
    main()
