"""ref_dump.py - dump official ultralytics reference activations for one image.

Feeds the *same* letterboxed NCHW tensor produced by yolo.cpp (--dump-input) so that
preprocessing differences cannot mask network differences, then records per-module
output statistics (mean/min/max) plus selected full tensors as .npy.

usage:
  python ref_dump.py --model yolov8n.pt --input build/input_v8n.f32 --out build/ref_v8n.json
"""
import argparse
import json
import os
import sys

import numpy as np
import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--input", required=True, help="raw float32 NCHW tensor from yolo.cpp --dump-input")
    ap.add_argument("--out", required=True, help="output json with per-module stats")
    ap.add_argument("--npy-dir", default="", help="optional dir to store full tensors")
    ap.add_argument("--size", type=int, default=640)
    args = ap.parse_args()

    from ultralytics import YOLO

    model = YOLO(args.model)
    net = model.model.float().eval()
    names = getattr(net, "names", None) or getattr(model, "names", None) or {}

    x = np.fromfile(args.input, dtype=np.float32).reshape(1, 3, args.size, args.size)
    t = torch.from_numpy(x.copy())

    stats = {}
    store = {}
    hooks = []

    def make_hook(name):
        def hook(_mod, _inp, out):
            if isinstance(out, (tuple, list)):
                out = out[0]
            if not isinstance(out, torch.Tensor):
                return
            o = out.detach().float().cpu().numpy()
            stats[name] = {
                "shape": list(o.shape),
                "mean": float(o.mean()),
                "min": float(o.min()),
                "max": float(o.max()),
            }
            if args.npy_dir:
                store[name] = o
        return hook

    # attach to every leaf-ish module with a stable name
    for name, mod in net.named_modules():
        if name == "":
            continue
        mod.register_forward_hook(make_hook(name))
        hooks.append(mod)

    with torch.no_grad():
        out = net(t)

    # Detect returns (y, preds) in non-export mode; keep the raw prediction dict too
    def summarize(o):
        if isinstance(o, (tuple, list)):
            return [summarize(v) for v in o]
        if isinstance(o, dict):
            return {k: summarize(v) for k, v in o.items()}
        if isinstance(o, torch.Tensor):
            a = o.detach().float().cpu().numpy()
            return {"shape": list(a.shape), "mean": float(a.mean()), "min": float(a.min()), "max": float(a.max())}
        return str(type(o))

    result = {"model": os.path.basename(args.model), "net_out": summarize(out), "modules": stats}
    if args.npy_dir:
        os.makedirs(args.npy_dir, exist_ok=True)
        for name, arr in store.items():
            safe = name.replace(".", "_")
            if arr.size <= 4_000_000:
                np.save(os.path.join(args.npy_dir, safe + ".npy"), arr)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=1)
    print(f"wrote {args.out}: {len(stats)} modules, names={len(names)}")


if __name__ == "__main__":
    main()
