"""Minimal example: the same shape as the ultralytics quickstart.

    python python/example.py models/yolov8n.pt build/test.ppm
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from yolocpp import YOLO  # noqa: E402


def main() -> None:
    model_path = sys.argv[1] if len(sys.argv) > 1 else "models/yolov8n.pt"
    image = sys.argv[2] if len(sys.argv) > 2 else "build/test.ppm"

    model = YOLO(model_path, backend="cpu", threads=16)
    results = model(image, conf=0.25, iou=0.7)

    for r in results:
        print(f"\n{r.orig_shape[1]}x{r.orig_shape[0]}, {len(r)} detections")
        for box, score, cls in zip(r.boxes.xyxy, r.boxes.conf, r.boxes.cls):
            x1, y1, x2, y2 = box
            print(f"  {r.names[int(cls)]:<15s} {score:.3f} [{x1:7.1f}, {y1:7.1f}, {x2:7.1f}, {y2:7.1f}]")
        r.save("python_out.png")
        print("  wrote python_out.png")


if __name__ == "__main__":
    main()
