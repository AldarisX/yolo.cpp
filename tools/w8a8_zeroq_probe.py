"""Small CPU adaptation of ZeroQ's distilled-data idea for YOLO calibration.

The upstream project optimizes synthetic images so that Conv outputs before BatchNorm match
the stored running statistics.  This probe follows that idea for YOLO's native 640 px input
and stores the resulting float tensors for the separate accuracy script.  It is an offline
experiment only; no upstream GPL code is copied and nothing here enters the runtime.

Example:
  uv run --no-project --python .venv-w8a8/Scripts/python.exe tools/w8a8_zeroq_probe.py \
      --model models/yolov8n.pt --out synthetic.npz --batch 2 --batches 1 \
      --steps 100 --threads 16
"""

from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from ultralytics import YOLO


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--batch", type=int, default=2)
    p.add_argument("--batches", type=int, default=1)
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--threads", type=int, default=16)
    p.add_argument("--lr", type=float, default=0.5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--target-mean", type=float, default=0.5)
    p.add_argument("--target-std", type=float, default=0.25)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    os.environ.setdefault("YOLO_OFFLINE", "1")
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    wrapper = YOLO(args.model)
    model = wrapper.model
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    stats = []
    bn_modules = [(name, module) for name, module in model.named_modules() if isinstance(module, nn.BatchNorm2d)]
    captures: list[torch.Tensor | None] = [None] * len(bn_modules)
    handles = []
    for item, (name, module) in enumerate(bn_modules):
        target_mean = module.running_mean.detach().flatten()
        target_std = (module.running_var.detach() + module.eps).sqrt().flatten()
        stats.append((name, target_mean, target_std))

        def hook(mod, inputs, item=item):
            captures[item] = inputs[0]

        handles.append(module.register_forward_pre_hook(hook))
    if not stats:
        raise SystemExit("model has no BatchNorm statistics; this probe cannot run")
    print(f"batch={args.batch} batches={args.batches} steps={args.steps} imgsz={args.imgsz} bn_layers={len(stats)}", flush=True)

    output: dict[str, np.ndarray] = {}
    total_start = time.perf_counter()
    for batch_index in range(args.batches):
        # Uniform [0,1] is closer to YOLO's unnormalised input than upstream's normalized input.
        data = torch.empty((args.batch, 3, args.imgsz, args.imgsz), dtype=torch.float32).uniform_(0.0, 1.0)
        data.requires_grad_(True)
        optimizer = torch.optim.Adam([data], lr=args.lr)
        started = time.perf_counter()
        for step in range(args.steps):
            for item in range(len(captures)):
                captures[item] = None
            optimizer.zero_grad(set_to_none=True)
            model(data)
            if any(x is None for x in captures):
                raise RuntimeError("a BatchNorm layer did not run during synthetic-data optimisation")
            mean_loss = data.new_zeros(())
            std_loss = data.new_zeros(())
            for item, (_name, target_mean, target_std) in enumerate(stats):
                x = captures[item]
                if x is None:
                    continue
                mean = x.mean(dim=(2, 3))
                std = x.var(dim=(2, 3), unbiased=False).add(1e-6).sqrt()
                mean_loss = mean_loss + (mean - target_mean[None, :]).pow(2).sum(dim=1).mean()
                std_loss = std_loss + (std - target_std[None, :]).pow(2).sum(dim=1).mean()
            in_mean = data.mean(dim=(2, 3))
            in_std = data.var(dim=(2, 3), unbiased=False).add(1e-6).sqrt()
            in_mean_loss = (in_mean - args.target_mean).pow(2).sum(dim=1).mean()
            in_std_loss = (in_std - args.target_std).pow(2).sum(dim=1).mean()
            loss = mean_loss + std_loss + in_mean_loss + in_std_loss
            loss.backward()
            optimizer.step()
            with torch.no_grad():
                data.clamp_(0.0, 1.0)
            if step == 0 or (step + 1) % 10 == 0 or step + 1 == args.steps:
                print(f"batch {batch_index + 1}/{args.batches} step {step + 1}/{args.steps} loss={loss.item():.6f} "
                      f"bn_mean={mean_loss.item():.6f} bn_std={std_loss.item():.6f} "
                      f"elapsed={time.perf_counter() - started:.1f}s", flush=True)
        output[f"batch_{batch_index}"] = data.detach().cpu().numpy().astype(np.float32)
    for handle in handles:
        handle.remove()
    np.savez(args.out, **output)
    meta = {
        "model": args.model, "batch": args.batch, "batches": args.batches, "steps": args.steps,
        "imgsz": args.imgsz, "bn_layers": len(stats),
        "target_mean": args.target_mean, "target_std": args.target_std,
        "wall_s": time.perf_counter() - total_start, "file": args.out,
    }
    with open(args.out + ".json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(json.dumps(meta), flush=True)


if __name__ == "__main__":
    main()
