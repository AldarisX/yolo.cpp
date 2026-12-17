"""ref_dets_tensor.py - official PyTorch detections from the SAME input tensor yolo.cpp used.

Removes preprocessing (letterbox/interpolation) from the comparison, so the remaining
difference is purely network numerics.  Boxes are mapped back to original image
coordinates with the letterbox parameters recorded in our JSON.

usage:
  python ref_dets_tensor.py --model yolov8n.pt --input build/input_v8n.f32 \
      --ours build/ours_v8n.json --out build/ref_v8n_t.json [--half]
"""
import argparse
import json

import numpy as np
import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--input", required=True)
    ap.add_argument("--ours", required=True, help="our JSON, used for imgsz/scale/pad and image size")
    ap.add_argument("--out", required=True)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--iou", type=float, default=0.45)
    ap.add_argument("--half", action="store_true", help="run the model in fp16 (half)")
    args = ap.parse_args()

    from ultralytics import YOLO
    try:
        from ultralytics.utils.nms import non_max_suppression
    except ImportError:
        from ultralytics.utils.ops import non_max_suppression

    with open(args.ours, encoding="utf-8") as f:
        mine = json.load(f)
    imgsz = int(mine["imgsz"])
    scale = float(mine["scale"])
    pad_x = int(mine["pad_x"])
    pad_y = int(mine["pad_y"])

    model = YOLO(args.model)
    net = model.model.float().eval()
    if args.half:
        net = net.half()
    x = np.fromfile(args.input, dtype=np.float32).reshape(1, 3, imgsz, imgsz)
    t = torch.from_numpy(x.copy())
    if args.half:
        t = t.half()

    with torch.no_grad():
        out = net(t)
    pred = out[0] if isinstance(out, (tuple, list)) else out
    dets = non_max_suppression(pred.float() if args.half else pred, args.conf, args.iou, max_det=300)[0]

    rows = []
    if dets is not None and len(dets):
        for d in dets.cpu().numpy():
            x1, y1, x2, y2, score, cls = d[:6]
            rows.append({
                "cls": int(cls),
                "name": str(model.names[int(cls)]),
                "score": float(score),
                "x1": (float(x1) - pad_x) / scale,
                "y1": (float(y1) - pad_y) / scale,
                "x2": (float(x2) - pad_x) / scale,
                "y2": (float(y2) - pad_y) / scale,
            })
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"model": args.model, "width": mine["width"], "height": mine["height"],
                   "half": bool(args.half), "detections": rows}, f, indent=1)
    print(f"wrote {args.out}: {len(rows)} detections ({'fp16' if args.half else 'fp32'}, same input tensor)")


if __name__ == "__main__":
    main()
