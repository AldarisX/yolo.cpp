"""Benchmark yolo.cpp HIP run() through the shared C API."""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dll", required=True)
    parser.add_argument("--rocm", required=True)
    parser.add_argument("--image", required=True)
    parser.add_argument("--reps", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("models", nargs="+")
    args = parser.parse_args()

    for rel in ("bin", r"lib\llvm\bin", r"lib\rocm_sysdeps\bin"):
        os.add_dll_directory(str(Path(args.rocm) / rel))

    os.environ["YOLO_CPP_DLL"] = str(Path(args.dll).resolve())
    cache = ROOT / "build-hip-104" / "miopen"
    cache.mkdir(parents=True, exist_ok=True)
    os.environ["MIOPEN_USER_DB_PATH"] = str(cache)
    os.environ["MIOPEN_CUSTOM_CACHE_DIR"] = str(cache)
    sys.path.insert(0, str(ROOT / "python"))

    from yolocpp import YOLO

    print("model,precision,run_ms,fps")
    for model in args.models:
        path = Path(model)
        if not path.is_absolute():
            path = ROOT / path
        for fp16 in (False, True):
            detector = YOLO(path, backend="hip", fp16=fp16)
            ms = detector.bench(args.image, reps=args.reps, warmup=args.warmup)
            precision = "fp16" if fp16 else "fp32"
            print(f"{path.name},{precision},{ms:.3f},{1000.0 / ms:.2f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
