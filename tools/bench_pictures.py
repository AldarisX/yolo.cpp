"""Benchmark yolo.cpp and PyTorch on the same folder of real images.

Every worker process handles one backend/ISA configuration so CPU dispatch and ROCm
DLL selection cannot leak between measurements. Images are resized to 640x640 once;
timing covers raw inference only and each full image round is followed by a cool-down.

Example:
  python tools/bench_pictures.py --rounds 3 --cooldown 5
"""

from __future__ import annotations

import argparse
import ctypes
import csv
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parent.parent
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".ppm", ".webp"}
DEFAULT_MODELS = [str(p) for p in sorted((ROOT / "models").glob("*.pt"))]


def apply_cpu_affinity(spec: str) -> str:
    if not spec:
        return ""
    if os.name != "nt":
        return ""
    mask = int(spec, 0)
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.GetCurrentProcess.restype = ctypes.c_void_p
    k32.SetProcessAffinityMask.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    k32.SetProcessAffinityMask.restype = ctypes.c_int
    k32.GetProcessAffinityMask.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t),
                                           ctypes.POINTER(ctypes.c_size_t)]
    k32.GetProcessAffinityMask.restype = ctypes.c_int
    process = k32.GetCurrentProcess()
    if not k32.SetProcessAffinityMask(process, ctypes.c_size_t(mask)):
        raise ctypes.WinError(ctypes.get_last_error())
    process_mask = ctypes.c_size_t()
    system_mask = ctypes.c_size_t()
    if not k32.GetProcessAffinityMask(process, ctypes.byref(process_mask), ctypes.byref(system_mask)):
        raise ctypes.WinError(ctypes.get_last_error())
    return f"0x{process_mask.value:X}"


def collect_images(folder: Path) -> list[Path]:
    paths = sorted(p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    if not paths:
        raise RuntimeError(f"no images found under {folder}")
    return paths


def prepare_cache(folder: Path, cache: Path) -> None:
    paths = collect_images(folder)
    images: list[np.ndarray] = []
    dropped = 0
    for index, path in enumerate(paths, 1):
        try:
            with Image.open(path) as im:
                rgb = im.convert("RGB").resize((640, 640), Image.Resampling.BILINEAR)
                images.append(np.asarray(rgb, dtype=np.uint8))
        except Exception as exc:
            dropped += 1
            print(f"skip {path}: {exc}", file=sys.stderr)
        if index % 10 == 0 or index == len(paths):
            print(f"decode {index}/{len(paths)}", file=sys.stderr, flush=True)
    if not images:
        raise RuntimeError("no decodable images")
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache, np.stack(images), allow_pickle=False)
    print(f"cache={cache} images={len(images)} dropped={dropped} size={cache.stat().st_size / 1048576:.1f} MB",
          file=sys.stderr, flush=True)


def load_cache(path: Path) -> np.ndarray:
    images = np.load(path, allow_pickle=False)
    if images.ndim != 4 or images.shape[1:] != (640, 640, 3):
        raise RuntimeError(f"bad image cache shape: {images.shape}")
    return images


def round_record(args: argparse.Namespace, round_index: int, times_ms: list[float]) -> dict[str, object]:
    values = np.asarray(times_ms, dtype=np.float64)
    mean_ms = float(values.mean())
    return {
        "model": Path(args.model).name,
        "config": args.config,
        "worker": args.worker,
        "precision": args.precision,
        "threads": args.threads,
        "round": round_index,
        "images": int(values.size),
        "mean_ms": mean_ms,
        "median_ms": float(np.median(values)),
        "p95_ms": float(np.percentile(values, 95)),
        "min_ms": float(values.min()),
        "max_ms": float(values.max()),
        "img_s": 1000.0 / mean_ms,
        "error": "",
        "affinity": args.cpu_affinity,
    }


def emit_round(args: argparse.Namespace, round_index: int, times_ms: list[float]) -> None:
    print(json.dumps(round_record(args, round_index, times_ms), separators=(",", ":")), flush=True)


def run_yolocpp_worker(args: argparse.Namespace, images: np.ndarray) -> None:
    if args.worker == "hip":
        rocm = Path(args.rocm).resolve()
        handles = []
        for rel in ("bin", r"lib\llvm\bin", r"lib\rocm_sysdeps\bin"):
            handles.append(os.add_dll_directory(str(rocm / rel)))
        globals()["_dll_directory_handles"] = handles
        os.environ["PATH"] = os.pathsep.join([
            str(rocm / "bin"),
            str(rocm / r"lib\llvm\bin"),
            str(rocm / r"lib\rocm_sysdeps\bin"),
            os.environ.get("PATH", ""),
        ])
        os.environ["HIP_PATH"] = str(rocm)
        os.environ["ROCM_PATH"] = str(rocm)
        os.environ["HIP_PLATFORM"] = "amd"
        os.environ["HIP_RUNTIME"] = "rocclr"
        cache = Path(args.hip_dll).resolve().parent / "miopen"
        cache.mkdir(parents=True, exist_ok=True)
        os.environ["MIOPEN_USER_DB_PATH"] = str(cache)
        os.environ["MIOPEN_CUSTOM_CACHE_DIR"] = str(cache)

    if args.isa:
        os.environ["YOLO_CPU"] = args.isa
    dll = args.hip_dll if args.worker == "hip" else args.dll
    os.environ["YOLO_CPP_DLL"] = str(Path(dll).resolve())
    sys.path.insert(0, str(ROOT / "python"))

    from yolocpp import YOLO

    fp16 = args.precision == "fp16"
    detector = YOLO(
        args.model,
        backend=args.worker,
        threads=args.threads,
        fp16=fp16,
        device=args.device,
    )
    rgb0 = images[0]
    bgr0 = np.ascontiguousarray(rgb0[:, :, ::-1])
    detector.bench(bgr0, reps=1, warmup=args.warmup)

    for round_index in range(1, args.rounds + 1):
        times_ms: list[float] = []
        for index, rgb in enumerate(images, 1):
            bgr = np.ascontiguousarray(rgb[:, :, ::-1])
            times_ms.append(detector.bench(bgr, reps=1, warmup=0))
            if index % 10 == 0 or index == len(images):
                print(f"{args.config} round {round_index}: {index}/{len(images)}", file=sys.stderr, flush=True)
        emit_round(args, round_index, times_ms)
        time.sleep(args.cooldown)


def run_torch_worker(args: argparse.Namespace, images: np.ndarray) -> None:
    import torch
    from ultralytics import YOLO

    torch.set_num_threads(args.threads)
    use_hip = args.worker == "torch-hip"
    device = torch.device("cuda" if use_hip else "cpu")
    dtype = torch.float16 if args.precision == "fp16" else torch.float32
    model = YOLO(args.model).model.eval().to(device=device, dtype=dtype)

    inputs = []
    for rgb in images:
        tensor = torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1))).float().div_(255.0)
        inputs.append(tensor.unsqueeze(0).to(device=device, dtype=dtype))

    def forward(tensor) -> None:
        model(tensor)
        if use_hip:
            torch.cuda.synchronize()

    with torch.no_grad():
        for _ in range(args.warmup):
            forward(inputs[0])
        for round_index in range(1, args.rounds + 1):
            times_ms: list[float] = []
            for index, tensor in enumerate(inputs, 1):
                start = time.perf_counter()
                model(tensor)
                if use_hip:
                    torch.cuda.synchronize()
                times_ms.append((time.perf_counter() - start) * 1000.0)
                if index % 10 == 0 or index == len(inputs):
                    print(f"{args.config} round {round_index}: {index}/{len(inputs)}", file=sys.stderr, flush=True)
            emit_round(args, round_index, times_ms)
            time.sleep(args.cooldown)


def run_worker(args: argparse.Namespace) -> int:
    actual_affinity = apply_cpu_affinity(args.cpu_affinity)
    if args.cpu_affinity:
        print(f"cpu affinity requested={args.cpu_affinity} actual={actual_affinity}", file=sys.stderr, flush=True)
        args.cpu_affinity = actual_affinity
    images = load_cache(Path(args.image_cache))
    if args.max_images > 0:
        images = images[:args.max_images]
    print(f"worker={args.worker} config={args.config} model={args.model} images={len(images)}",
          file=sys.stderr, flush=True)
    if args.worker in ("cpu", "hip", "vulkan"):
        run_yolocpp_worker(args, images)
    else:
        run_torch_worker(args, images)
    return 0


def configs(threads: int) -> list[dict[str, object]]:
    all_configs = [
        {"config": "cpu-avx512", "worker": "cpu", "precision": "fp32", "threads": threads, "isa": "avx512", "device": -1},
        {"config": "cpu-avx2", "worker": "cpu", "precision": "fp32", "threads": threads, "isa": "avx2", "device": -1},
        {"config": "vulkan-610m", "worker": "vulkan", "precision": "fp32", "threads": threads, "isa": "", "device": 0},
        {"config": "vulkan-610m-fp16", "worker": "vulkan", "precision": "fp16", "threads": threads, "isa": "", "device": 0},
        {"config": "vulkan-rtx5070", "worker": "vulkan", "precision": "fp32", "threads": threads, "isa": "", "device": 1},
        {"config": "vulkan-rtx5070-fp16", "worker": "vulkan", "precision": "fp16", "threads": threads, "isa": "", "device": 1},
        {"config": "hip-610m", "worker": "hip", "precision": "fp32", "threads": threads, "isa": "", "device": 0},
        {"config": "hip-610m-fp16", "worker": "hip", "precision": "fp16", "threads": threads, "isa": "", "device": 0},
        # AXWork (10.24.18.43): RX 6800 XT = Vulkan device 0, Arc A380 = Vulkan device 1
        {"config": "vulkan-6800xt", "worker": "vulkan", "precision": "fp32", "threads": threads, "isa": "", "device": 0},
        {"config": "vulkan-6800xt-fp16", "worker": "vulkan", "precision": "fp16", "threads": threads, "isa": "", "device": 0},
        {"config": "vulkan-a380", "worker": "vulkan", "precision": "fp32", "threads": threads, "isa": "", "device": 1},
        {"config": "vulkan-a380-fp16", "worker": "vulkan", "precision": "fp16", "threads": threads, "isa": "", "device": 1},
        {"config": "hip-6800xt", "worker": "hip", "precision": "fp32", "threads": threads, "isa": "", "device": 0},
        {"config": "hip-6800xt-fp16", "worker": "hip", "precision": "fp16", "threads": threads, "isa": "", "device": 0},
        {"config": "torch-cpu", "worker": "torch-cpu", "precision": "fp32", "threads": threads, "isa": "", "device": -1},
        {"config": "torch-hip", "worker": "torch-hip", "precision": "fp32", "threads": threads, "isa": "", "device": 0},
        {"config": "torch-hip-fp16", "worker": "torch-hip", "precision": "fp16", "threads": threads, "isa": "", "device": 0},
    ]
    return all_configs


def write_summary(records: list[dict[str, object]], csv_path: Path) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)

    groups: dict[tuple[str, str], list[float]] = {}
    for row in records:
        if row.get("error"):
            continue
        key = (str(row["model"]), str(row["config"]))
        groups.setdefault(key, []).append(float(row["mean_ms"]))

    print("\nmedian across rounds")
    print(f"{'model':12s} {'config':22s} {'ms/image':>9s} {'image/s':>9s}")
    for (model, config), values in sorted(groups.items()):
        median_ms = statistics.median(values)
        print(f"{model:12s} {config:22s} {median_ms:9.3f} {1000.0 / median_ms:9.2f}")


def run_suite(args: argparse.Namespace) -> int:
    cache = Path(args.image_cache)
    if args.refresh_cache or not cache.is_file():
        prepare_cache(Path(args.pictures), cache)
    else:
        print(f"reuse cache={cache}", file=sys.stderr)

    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, object]] = []
    with output.open("w", encoding="utf-8") as log:
        only = {c.strip() for c in args.only_configs.split(",") if c.strip()}
        selected = [c for c in configs(args.threads) if not only or c["config"] in only]
        for model in args.models:
            for config in selected:
                cmd = [
                    sys.executable, "-B", str(Path(__file__).resolve()), "--worker", str(config["worker"]),
                    "--config", str(config["config"]), "--model", str(model), "--precision", str(config["precision"]),
                    "--threads", str(config["threads"]), "--isa", str(config["isa"]), "--device", str(config["device"]),
                    "--rounds", str(args.rounds), "--cooldown", str(args.cooldown), "--warmup", str(args.warmup),
                    "--image-cache", str(cache), "--dll", args.dll, "--hip-dll", args.hip_dll, "--rocm", args.rocm,
                    "--max-images", str(args.max_images),
                    "--cpu-affinity", args.cpu_affinity,
                ]
                print(f"\n[{Path(model).name}] {config['config']}", file=sys.stderr, flush=True)
                proc = subprocess.run(cmd, text=True, capture_output=True)
                if proc.stderr:
                    print(proc.stderr, file=sys.stderr, end="")
                if proc.returncode != 0:
                    print(proc.stdout, file=sys.stderr, end="")
                    if not args.continue_on_error:
                        raise RuntimeError(f"worker failed ({proc.returncode}): {config['config']} / {model}")
                    row = {
                        "model": Path(model).name, "config": config["config"], "worker": config["worker"],
                        "precision": config["precision"], "threads": config["threads"], "round": 0,
                        "images": 0, "mean_ms": None, "median_ms": None, "p95_ms": None, "min_ms": None,
                        "max_ms": None, "img_s": None, "error": proc.stderr.strip().splitlines()[-1],
                        "affinity": args.cpu_affinity,
                    }
                    records.append(row)
                    log.write(json.dumps(row, separators=(",", ":")) + "\n")
                    log.flush()
                    time.sleep(args.cooldown)
                    continue
                for line in proc.stdout.splitlines():
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    records.append(row)
                    log.write(line + "\n")
                    log.flush()
                time.sleep(args.cooldown)

    write_summary(records, output.with_suffix(".csv"))
    print(f"\nraw={output}\ncsv={output.with_suffix('.csv')}")
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", choices=("cpu", "hip", "vulkan", "torch-cpu", "torch-hip"))
    parser.add_argument("--config", default="")
    parser.add_argument("--model")
    parser.add_argument("--precision", choices=("fp32", "fp16"), default="fp32")
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument("--isa", default="")
    parser.add_argument("--device", type=int, default=-1)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--cooldown", type=float, default=5.0)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--max-images", type=int, default=0)
    parser.add_argument("--cpu-affinity", default="")
    parser.add_argument("--image-cache", default=str(ROOT / "build" / "bench-pictures-640-rgb.npy"))
    parser.add_argument("--pictures", default=r"C:\Users\admin\Pictures")
    parser.add_argument("--refresh-cache", action="store_true")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--out", default=str(ROOT / "build" / "bench-pictures.jsonl"))
    parser.add_argument("--dll", default=str(ROOT / "build" / "Release" / "yolocpp.dll"))
    parser.add_argument("--hip-dll", default=str(ROOT / "build-hip-104" / "Release" / "yolocpp.dll"))
    parser.add_argument("--rocm", default=r"D:\Data\rocm\10.4")
    parser.add_argument("--only-configs", default="")
    parser.add_argument("--continue-on-error", action="store_true")
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.prepare_only:
        prepare_cache(Path(args.pictures), Path(args.image_cache))
        return 0
    if args.worker:
        if not args.model:
            raise SystemExit("--model is required in worker mode")
        return run_worker(args)
    return run_suite(args)


if __name__ == "__main__":
    raise SystemExit(main())
