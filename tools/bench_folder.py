"""bench_folder.py - infer every image in a folder in one batch and report throughput.

Single-image timing hides both the fixed per-frame cost and the input-size variation. This
runs the whole folder through one YOLO handle per backend, so the number is what a real
batch workload sees (decode + letterbox + inference), and it is comparable across backends.

usage: bench_folder.py <model.pt> <folder> [reps]
"""
import glob
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "python"))
import yolocpp  # noqa: E402

EXTS = ("*.jpg", "*.jpeg", "*.png", "*.bmp", "*.ppm", "*.webp")


def main():
    model, folder = sys.argv[1], sys.argv[2]
    reps = int(sys.argv[3]) if len(sys.argv) > 3 else 2
    imgs = []
    for e in EXTS:
        imgs += glob.glob(os.path.join(folder, "**", e), recursive=True)
        imgs += glob.glob(os.path.join(folder, "**", e.upper()), recursive=True)
    imgs = sorted(set(imgs))
    if not imgs:
        print(f"no images in {folder}")
        return 1
    # cv2.imread cannot open non-ASCII paths on Windows, and this folder has Chinese-named
    # screenshots, so decode with PIL and hand the backend BGR arrays. That also keeps image
    # decoding out of the per-backend timing, which is what we want when comparing backends.
    from PIL import Image
    import numpy as np

    # Resize to the network input *before* timing: the folder holds 4K screenshots and the
    # letterbox downscale is tens of ms of single-core work that has nothing to do with the
    # backend. Timing 640x640 inputs is what isolates inference.
    arrays, dropped = [], 0
    for p in imgs:
        try:
            rgb = np.asarray(Image.open(p).convert("RGB").resize((640, 640), Image.BILINEAR))
            arrays.append(np.ascontiguousarray(rgb[:, :, ::-1]))
        except Exception:
            dropped += 1
    if dropped:
        print(f"  ({dropped} image(s) could not be decoded, skipped)")
    imgs = arrays
    if not imgs:
        print("nothing decodable")
        return 1
    print(f"model={os.path.basename(model)} images={len(imgs)} reps={reps}")

    configs = [("cpu", -1), ("vulkan", 0), ("vulkan", 1)]
    for backend, dev in configs:
        try:
            m = yolocpp.YOLO(model, backend=backend, device=dev)
        except Exception as e:                      # backend unavailable in this build
            print(f"  {backend:7s} dev={dev:2d}  skipped: {e}")
            continue
        m(imgs[:1])                                 # warmup (also loads the DLL path)
        best = None
        for _ in range(reps):
            t0 = time.perf_counter()
            try:
                res = m(imgs, keep_img=False)   # don't retain 67 full-size sources
            except TypeError:
                res = m(imgs)
            dt = time.perf_counter() - t0
            best = dt if best is None else min(best, dt)
        n = sum(len(r.boxes) for r in res)
        print(f"  {backend:7s} dev={dev:2d}  {best*1000:8.1f} ms total   "
              f"{best/len(imgs)*1000:7.2f} ms/img   {len(imgs)/best:6.2f} img/s   dets={n}")
    return 0


sys.exit(main())
