"""Offline W8A8 accuracy probe for the yolo.cpp quantization decision.

This is not a runtime implementation.  It compares the floating-point detector with a
fake-quantized detector after folding BatchNorm, using min/max activation ranges collected
ONLY from synthetic inputs produced without images by w8a8_zeroq_probe.py.  Validation
images are used only for measuring accuracy, never for calibration.  The simulated Conv2d
keeps quantized inputs and weights as dequantized float tensors before calling PyTorch.

Run from the repository root with the uv-managed environment:
  uv run --no-project --python .venv-w8a8/Scripts/python.exe tools/w8a8_spike.py ...
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import random
import re
import time

import numpy as np
import torch
import torch.nn as nn

from ultralytics import YOLO


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True)
    p.add_argument("--data", required=True, help="dataset YAML used for validation")
    p.add_argument("--calib-npz", required=True,
                   help="synthetic float inputs produced without images by w8a8_zeroq_probe.py")
    p.add_argument("--weights", choices=("sym", "asym"), default="sym")
    p.add_argument("--threads", type=int, default=16)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--calib-batch", type=int, default=4)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--skip-regex", default="", help="regex of Conv2d module names to leave FP32")
    p.add_argument("--keep-head-fp32", action="store_true",
                   help="leave every Conv2d inside the Detect head at full precision (upper bound for FP16 head)")
    p.add_argument("--head-fp16", action="store_true",
                   help="execute Detect-head convolutions with FP16 operands and cast the result back to FP32")
    p.add_argument("--skip-baseline", action="store_true")
    p.add_argument("--skip-w8a8", action="store_true")
    p.add_argument("--out", required=True)
    return p.parse_args()


class FakeQuantConv2d(nn.Conv2d):
    """Conv2d whose input and weight are rounded to 8-bit grids before a float convolution."""

    def __init__(self, conv: nn.Conv2d, act_range: torch.Tensor, weights_sym: bool) -> None:
        super().__init__(
            conv.in_channels,
            conv.out_channels,
            conv.kernel_size,
            conv.stride,
            conv.padding,
            conv.dilation,
            conv.groups,
            conv.bias is not None,
            conv.padding_mode,
            device=conv.weight.device,
            dtype=conv.weight.dtype,
        )
        amin, amax = act_range
        amin = min(float(amin), 0.0)
        amax = max(float(amax), 0.0)
        scale = (amax - amin) / 255.0
        if scale <= 1e-12:
            self.act_scale = 1.0
            self.act_zero = 0.0
        else:
            self.act_scale = scale
            self.act_zero = float(np.clip(round(-amin / scale), 0, 255))
        if not np.isfinite(self.act_scale) or self.act_scale <= 0:
            raise ValueError(f"invalid activation range {amin}..{amax}")

        with torch.no_grad():
            self.weight.copy_(fake_quant_weight(conv.weight, weights_sym))
            if conv.bias is not None:
                self.bias.copy_(conv.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        q = torch.round(x / self.act_scale + self.act_zero).clamp_(0, 255)
        x = (q - self.act_zero) * self.act_scale
        return self._conv_forward(x, self.weight, self.bias)


class HalfConv2d(nn.Conv2d):
    """Detect-head convolution with FP16 operands and FP32 graph boundaries.

    The surrounding SiLU/add/concat ops still run in FP32 in this probe, so this isolates the
    numerical effect of running the head convolutions in FP16 without claiming to simulate
    every backend instruction.
    """

    def __init__(self, conv: nn.Conv2d) -> None:
        super().__init__(
            conv.in_channels, conv.out_channels, conv.kernel_size, conv.stride, conv.padding,
            conv.dilation, conv.groups, conv.bias is not None, conv.padding_mode,
            device=conv.weight.device, dtype=conv.weight.dtype,
        )
        with torch.no_grad():
            self.weight.copy_(conv.weight)
            if conv.bias is not None:
                self.bias.copy_(conv.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weight = self.weight.to(torch.float16)
        bias = None if self.bias is None else self.bias.to(torch.float16)
        return self._conv_forward(x.to(torch.float16), weight, bias).to(x.dtype)


def fake_quant_weight(weight: torch.Tensor, symmetric: bool) -> torch.Tensor:
    w = weight.detach()
    oc = w.shape[0]
    flat = w.reshape(oc, -1)
    if symmetric:
        # Symmetric per-output-channel weights are what a standard INT8 kernel consumes.
        scale = flat.abs().amax(dim=1).clamp_min(1e-12) / 127.0
        q = torch.round(flat / scale[:, None]).clamp_(-127, 127)
        return (q * scale[:, None]).reshape_as(w)
    wmin = flat.amin(dim=1)
    wmax = flat.amax(dim=1)
    wmin = torch.minimum(wmin, torch.zeros_like(wmin))
    wmax = torch.maximum(wmax, torch.zeros_like(wmax))
    scale = ((wmax - wmin) / 255.0).clamp_min(1e-12)
    zero = torch.round(-128.0 - wmin / scale).clamp_(-128, 127)
    q = torch.round(flat / scale[:, None] + zero[:, None]).clamp_(-128, 127)
    return ((q - zero[:, None]) * scale[:, None]).reshape_as(w)


class ActivationRanges:
    def __init__(self) -> None:
        self.lo: dict[str, float] = {}
        self.hi: dict[str, float] = {}

    def observe(self, name: str, tensor: torch.Tensor) -> None:
        lo = float(tensor.amin().item())
        hi = float(tensor.amax().item())
        if name in self.lo:
            self.lo[name] = min(self.lo[name], lo)
            self.hi[name] = max(self.hi[name], hi)
        else:
            self.lo[name] = lo
            self.hi[name] = hi


def install_observers(model: nn.Module) -> tuple[ActivationRanges, list]:
    ranges = ActivationRanges()
    handles = []
    for name, module in model.named_modules():
        if isinstance(module, nn.Conv2d):
            def hook(_mod, inputs, name=name):
                ranges.observe(name, inputs[0].detach())
            handles.append(module.register_forward_pre_hook(hook))
    return ranges, handles


def summarise(metrics) -> dict:
    box = metrics.box
    return {
        "map50": float(box.map50),
        "map75": float(box.map75),
        "map": float(box.map),
        "precision": float(box.mp),
        "recall": float(box.mr),
        "inference_ms": float(metrics.speed.get("inference", 0.0)),
    }


def main() -> None:
    args = parse_args()
    if args.keep_head_fp32 and args.head_fp16:
        raise SystemExit("--keep-head-fp32 and --head-fp16 are mutually exclusive")
    torch.set_num_threads(args.threads)
    torch.set_grad_enabled(False)
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    os.environ.setdefault("YOLO_OFFLINE", "1")

    with np.load(args.calib_npz) as data:
        npz_batches = [data[k] for k in sorted(data.files)]
    if not npz_batches:
        raise SystemExit("empty synthetic calibration archive")
    n_calib = sum(len(b) for b in npz_batches)
    print(f"model={args.model} weights={args.weights} synthetic_calibration_images={n_calib}", flush=True)

    wrapper = YOLO(args.model)
    model = wrapper.model
    model.fuse(verbose=False)
    model.eval()
    convs = [(n, m) for n, m in model.named_modules() if isinstance(m, nn.Conv2d)]
    print(f"fused conv2d nodes={len(convs)} batchnorm={sum(isinstance(m, nn.BatchNorm2d) for m in model.modules())}", flush=True)

    result: dict = {
        "model": args.model,
        "weights": args.weights,
        "synthetic_calibration_images": n_calib,
        "calibration_source": "BN-statistics synthetic inputs; no real images",
        "conv_nodes": len(convs),
        "skip_regex": args.skip_regex,
        "keep_head_fp32": args.keep_head_fp32,
        "head_fp16": args.head_fp16,
    }
    run_dir = Path(os.environ.get("TEMP", ".")) / "yolo-w8a8-runs"
    run_dir.mkdir(parents=True, exist_ok=True)

    if not args.skip_baseline:
        t0 = time.perf_counter()
        baseline = wrapper.val(
            data=args.data, split="val", imgsz=args.imgsz, batch=args.batch, device="cpu",
            workers=0, rect=False, plots=False, save_json=False, verbose=False,
            project=str(run_dir), name="fp32", exist_ok=True,
        )
        result["fp32"] = summarise(baseline)
        result["fp32"]["wall_s"] = time.perf_counter() - t0
        print("fp32", json.dumps(result["fp32"]), flush=True)
        if args.skip_w8a8:
            Path(args.out).write_text(json.dumps(result, indent=2), encoding="utf-8")
            return

    ranges, handles = install_observers(model)
    t0 = time.perf_counter()
    seen = 0
    for array in npz_batches:
        for start in range(0, len(array), args.calib_batch):
            x = torch.from_numpy(array[start:start + args.calib_batch])
            model(x)
            seen += len(x)
            print(f"calibrate {seen}/{n_calib}", flush=True)
    for handle in handles:
        handle.remove()
    result["calibration_wall_s"] = time.perf_counter() - t0
    missing = [name for name, _ in convs if name not in ranges.lo]
    if missing:
        raise RuntimeError(f"no calibration activation observed for: {missing[:5]}")

    # Freeze the measured statistics before changing the model in place.
    measured = {name: (ranges.lo[name], ranges.hi[name]) for name, _ in convs}
    result["activation"] = "uint8 affine per-tensor, min/max including zero"
    result["calibrated_nodes"] = len(measured)

    replaced = 0
    skipped: list[str] = []
    skip_re = re.compile(args.skip_regex) if args.skip_regex else None
    head_prefixes = []
    if args.keep_head_fp32 or args.head_fp16:
        for name, module in model.named_modules():
            if module.__class__.__name__ == "Detect":
                head_prefixes.append(name + ".")
    result["head_prefixes"] = head_prefixes
    result["skipped_precision"] = "FP32 head" if args.keep_head_fp32 else (
        "FP16 head convolutions, FP32 elementwise boundaries" if args.head_fp16 else "none")
    head_fp16_nodes: list[str] = []
    for name, module in list(model.named_modules()):
        if not isinstance(module, nn.Conv2d):
            continue
        is_head = any(name.startswith(p) for p in head_prefixes)
        if is_head and args.head_fp16:
            parent_path, _, leaf = name.rpartition(".")
            parent = model.get_submodule(parent_path) if parent_path else model
            setattr(parent, leaf, HalfConv2d(module))
            head_fp16_nodes.append(name)
            continue
        if (skip_re and skip_re.search(name)) or (is_head and args.keep_head_fp32):
            skipped.append(name)
            continue
        parent_path, _, leaf = name.rpartition(".")
        parent = model.get_submodule(parent_path) if parent_path else model
        setattr(parent, leaf, FakeQuantConv2d(module, torch.tensor(measured[name]), args.weights == "sym"))
        replaced += 1
    result["quantized_nodes"] = replaced
    result["skipped_nodes"] = skipped
    result["head_fp16_nodes"] = head_fp16_nodes
    result["activation_ranges"] = {
        n: [measured[n][0], measured[n][1]] for n in sorted(measured)
    }
    print(f"wrapped conv2d nodes={replaced} skipped={len(skipped)}", flush=True)

    t0 = time.perf_counter()
    quant = wrapper.val(
        data=args.data, split="val", imgsz=args.imgsz, batch=args.batch, device="cpu",
        workers=0, rect=False, plots=False, save_json=False, verbose=False,
        project=str(run_dir), name=f"w8a8-{args.weights}", exist_ok=True,
    )
    result["w8a8"] = summarise(quant)
    result["w8a8"]["wall_s"] = time.perf_counter() - t0
    if "fp32" in result:
        result["delta_map"] = result["w8a8"]["map"] - result["fp32"]["map"]
        result["delta_map50"] = result["w8a8"]["map50"] - result["fp32"]["map50"]
        result["delta_recall"] = result["w8a8"]["recall"] - result["fp32"]["recall"]
    print("w8a8", json.dumps(result["w8a8"]), flush=True)
    Path(args.out).write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
