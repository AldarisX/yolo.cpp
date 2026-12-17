"""torch_fp16_ref.py - how much do the *official* torch activations move when the same
forward pass is run in fp16 instead of fp32?  Gives the noise floor against which the
yolo.cpp Vulkan fp16 path has to be judged.

usage: torch_fp16_ref.py <model.pt> <input.f32> [--gpu]
"""
import sys

import numpy as np
import torch


def cos(a, b):
    a = a.reshape(-1).double()
    b = b.reshape(-1).double()
    na, nb = a.norm(), b.norm()
    return float(a @ b / (na * nb)) if na > 0 and nb > 0 else 0.0


def main():
    model_path, input_path = sys.argv[1], sys.argv[2]
    use_gpu = "--gpu" in sys.argv and torch.cuda.is_available()

    from ultralytics import YOLO

    m = YOLO(model_path).model.eval()
    x = torch.from_numpy(np.fromfile(input_path, dtype=np.float32).reshape(1, 3, 640, 640))

    dev = torch.device("cuda" if use_gpu else "cpu")
    m = m.to(dev)
    with torch.no_grad():
        y32 = m(x.to(dev))
        y16 = m.half()(x.half().to(dev))
    if not isinstance(y32, (list, tuple)):
        y32, y16 = [y32], [y16]

    print(f"device={dev}  outputs={len(y32)}")
    for i, (a, b) in enumerate(zip(y32, y16)):
        a = a.float().cpu()
        b = b.float().cpu()
        d = (a - b).abs()
        print(f"  out{i} {tuple(a.shape)}  cos={cos(a, b):.6f}  max|diff|={d.max():.3e}  "
              f"rms={d.pow(2).mean().sqrt():.3e}  max|a|={a.abs().max():.3f}")


main()
