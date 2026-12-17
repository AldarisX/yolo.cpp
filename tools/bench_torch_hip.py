"""Benchmark raw Ultralytics model forward on the active PyTorch HIP device."""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch
from ultralytics import YOLO


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reps", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("models", nargs="+")
    args = parser.parse_args()

    print("model,precision,raw_ms,fps")
    for model_arg in args.models:
        model_path = Path(model_arg)
        for fp16 in (False, True):
            model = YOLO(model_path).model.eval()
            model = (model.half() if fp16 else model.float()).to("cuda")
            dtype = torch.float16 if fp16 else torch.float32
            x = torch.zeros(1, 3, 640, 640, device="cuda", dtype=dtype)
            with torch.no_grad():
                for _ in range(args.warmup):
                    model(x)
                torch.cuda.synchronize()
                start = time.perf_counter()
                for _ in range(args.reps):
                    model(x)
                torch.cuda.synchronize()
                ms = (time.perf_counter() - start) * 1000.0 / args.reps
            precision = "fp16" if fp16 else "fp32"
            print(f"{model_path.name},{precision},{ms:.3f},{1000.0 / ms:.2f}", flush=True)
            del model, x
            torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
