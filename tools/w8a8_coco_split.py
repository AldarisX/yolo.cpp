"""Build a COCO val2017 evaluation view for the image-free W8A8 probe.

Images are hard-linked (or symlinked as a fallback) into a YOLO-layout directory; official
COCO annotations are converted to YOLO label files.  No image is used for quantization:
calibration comes solely from BN-statistics synthetic inputs.  A deterministic reserved
subset is excluded from the evaluation list so accuracy can be measured on an untouched
holdout (5000 -> 4500 images with --exclude-count 500).

Example:
  uv run --no-project --python .venv-w8a8/Scripts/python.exe tools/w8a8_coco_split.py \
      --images-dir .../val2017 --annotations .../instances_val2017.json \
      --out-dir .../coco-w8a8 --exclude-count 500 --seed 0
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import random


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--images-dir", required=True)
    p.add_argument("--annotations", required=True, help="instances_val2017.json")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--exclude-count", type=int, default=500,
                   help="images excluded from evaluation; never used for calibration")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def link_or_copy(src: Path, dst: Path) -> None:
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        try:
            os.symlink(src, dst)
        except OSError:
            import shutil
            shutil.copy2(src, dst)


def main() -> None:
    args = parse_args()
    out = Path(args.out_dir)
    images_dir = out / "images" / "val2017"
    labels_dir = out / "labels" / "val2017"
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)

    coco = json.loads(Path(args.annotations).read_text(encoding="utf-8"))
    categories = sorted(coco["categories"], key=lambda c: c["id"])
    cls_of = {c["id"]: i for i, c in enumerate(categories)}
    by_image: dict[int, list[dict]] = {}
    for ann in coco["annotations"]:
        if ann.get("iscrowd", 0):
            continue
        by_image.setdefault(ann["image_id"], []).append(ann)
    images = sorted(coco["images"], key=lambda x: x["file_name"])
    if not images:
        raise SystemExit("annotation file contains no images")

    labels_written = 0
    for image in images:
        src = Path(args.images_dir) / image["file_name"]
        if not src.is_file():
            raise FileNotFoundError(src)
        link_or_copy(src, images_dir / image["file_name"])
        w, h = float(image["width"]), float(image["height"])
        lines = []
        for ann in by_image.get(image["id"], []):
            if ann.get("iscrowd", 0) or ann.get("category_id") not in cls_of:
                continue
            x, y, bw, bh = map(float, ann["bbox"])
            x1, y1 = max(0.0, x), max(0.0, y)
            x2, y2 = min(w, x + bw), min(h, y + bh)
            if x2 <= x1 or y2 <= y1:
                continue
            cx, cy = (x1 + x2) / (2.0 * w), (y1 + y2) / (2.0 * h)
            nw, nh = (x2 - x1) / w, (y2 - y1) / h
            lines.append(f"{cls_of[ann['category_id']]} {cx:.8f} {cy:.8f} {nw:.8f} {nh:.8f}\n")
        (labels_dir / (Path(image["file_name"]).stem + ".txt")).write_text("".join(lines), encoding="ascii")
        labels_written += 1

    names = sorted(images, key=lambda x: x["file_name"])
    rng = random.Random(args.seed)
    if args.exclude_count < 0 or args.exclude_count > len(names):
        raise SystemExit(f"exclude-count must be within 0..{len(names)}")
    excluded = set(rng.sample([x["file_name"] for x in names], args.exclude_count))
    eval_names = [x["file_name"] for x in names if x["file_name"] not in excluded]
    excluded_names = [x["file_name"] for x in names if x["file_name"] in excluded]
    (out / "excluded.txt").write_text("".join(str((images_dir / n).resolve()) + "\n" for n in excluded_names), encoding="utf-8")
    (out / "val.txt").write_text("".join(str((images_dir / n).resolve()) + "\n" for n in eval_names), encoding="utf-8")

    yaml = [
        f"path: {out.resolve().as_posix()}",
        "train: val.txt",
        "val: val.txt",
        "names:",
    ]
    yaml += [f"  {i}: {c['name']}" for i, c in enumerate(categories)]
    (out / "coco-w8a8.yaml").write_text("\n".join(yaml) + "\n", encoding="utf-8")
    print(json.dumps({
        "images": len(images), "labels": labels_written,
        "excluded_from_evaluation": len(excluded_names), "evaluation": len(eval_names),
        "yaml": str(out / "coco-w8a8.yaml"), "image_calibration": "none (synthetic only)",
    }, indent=2))


if __name__ == "__main__":
    main()
