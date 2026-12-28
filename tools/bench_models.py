#!/usr/bin/env python3
"""Benchmark all backends / models and write build/bench_models.md.

Usage (from any directory, after building):
    .venv-bench\\Scripts\\python.exe tools\\bench_models.py

Environment:
    YOLO_EXE           path to yolo.exe, default build-multi/Release/yolo.exe
    YOLO_BENCH_ROUNDS  median rounds, default 3
    YOLO_BENCH_ITERS   --bench N value, default 20
Missing backends/models are reported and skipped (shown as '-' in the table).
"""
import os
import re
import statistics
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
EXE = os.environ.get("YOLO_EXE", os.path.join("build-multi", "Release", "yolo.exe"))
IMG = os.path.join("build", "first.ppm")
MODELS = [("best", os.path.join("models", "best.pt")), ("yolov8n", os.path.join("models", "yolov8n.pt")),
          ("yolo11n", os.path.join("models", "yolo11n.pt")), ("yolo26n", os.path.join("models", "yolo26n.pt")),
          ("yolo11s", os.path.join("models", "yolo11s.pt"))]
CONFIGS = [
    ("cpu", "cpu", [], None),
    ("onednn-fp32", "onednn", [], None),
    ("onednn-fp16", "onednn", ["--fp16"], None),
    ("hip-fp32", "hip", [], None),
    ("hip-fp16", "hip", ["--fp16"], None),
    ("vk-A380-fp32", "vulkan", ["--vk-device", "0"], None),
    ("vk-A380-fp16", "vulkan", ["--vk-device", "0", "--fp16"], None),
    ("vk-A380-fp16-legacy", "vulkan", ["--vk-device", "0", "--fp16"], "1"),
    ("vk-6800-fp32", "vulkan", ["--vk-device", "1"], None),
    ("vk-6800-fp16", "vulkan", ["--vk-device", "1", "--fp16"], None),
    ("vk-6800-fp16-legacy", "vulkan", ["--vk-device", "1", "--fp16"], "1"),
]
ROUNDS = int(os.environ.get("YOLO_BENCH_ROUNDS", "3"))
ITERS = os.environ.get("YOLO_BENCH_ITERS", "20")
results = {m[0]: {} for m in MODELS}
failed = set()
for mname, mpath in MODELS:
    if not os.path.exists(mpath):
        print("SKIP model", mpath, flush=True)
        continue
    for label, backend, extra, f16acc in CONFIGS:
        if (mname, label) in failed:
            results[mname][label] = None
            continue
        vals = []
        for _ in range(ROUNDS):
            env = dict(os.environ)
            env.pop("YOLO_VK_F16_ACC", None)
            if f16acc is not None:
                env["YOLO_VK_F16_ACC"] = f16acc
            r0 = subprocess.run([EXE, "--model", mpath, "--image", IMG, "--backend", backend] + extra +
                                ["--bench", ITERS], capture_output=True, text=True, env=env)
            m = re.search(r"inference:\s*([0-9.]+)\s*ms", r0.stdout + r0.stderr)
            if not m:
                print("FAILED", mname, label, r0.returncode, (r0.stdout + r0.stderr)[-300:], flush=True)
                results[mname][label] = None
                failed.add((mname, label))
                break
            vals.append(float(m.group(1)))
        if vals and len(vals) == ROUNDS:
            results[mname][label] = statistics.median(vals)
            print(f"{mname:9s} {label:20s} median={results[mname][label]:7.2f} ms  runs={vals}", flush=True)

os.makedirs("build", exist_ok=True)
cols = [c[0] for c in CONFIGS]
with open(os.path.join("build", "bench_models.md"), "w", encoding="utf-8") as f:
    f.write("| model | " + " | ".join(cols) + " |\n|---|" + "---|" * len(cols) + "\n")
    for mname, _ in MODELS:
        row = []
        for c in cols:
            v = results[mname].get(c)
            row.append(f"{v:.2f}" if isinstance(v, (int, float)) else "-")
        f.write("| " + mname + " | " + " | ".join(row) + " |\n")
print(open(os.path.join("build", "bench_models.md"), encoding="utf-8").read())
