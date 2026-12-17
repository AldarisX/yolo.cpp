"""bench_torch.py - reference timing of the official PyTorch (CPU) forward pass.

Times the raw module forward (no NMS / no decode) on a fixed 1x3x640x640 tensor so
the number is directly comparable to what `yolo --bench` reports for the core graph.

usage:
  python bench_torch.py [--threads 16] [--reps 10] model1.pt model2.pt
"""
import argparse
import os
import time

import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("models", nargs="+")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    from ultralytics import YOLO

    x = torch.zeros(1, 3, 640, 640)
    for path in args.models:
        model = YOLO(path).model.float().eval()
        with torch.no_grad():
            for _ in range(3):
                model(x)
            t = time.perf_counter()
            for _ in range(args.reps):
                model(x)
            dt = (time.perf_counter() - t) / args.reps * 1000.0
        print(f"{os.path.basename(path):16s} torch cpu fp32: {dt:7.2f} ms")
        del model


if __name__ == "__main__":
    main()
