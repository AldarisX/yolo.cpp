"""compare_dets.py - same-precision detection comparison (our engine vs official PyTorch).

Both JSONs use the layout written by `yolo --json` / `tools/official_dets.py`.
Boxes are greedily matched by class + IoU, then coordinate/score deltas are reported
in pixels of the original image.

usage:
  python compare_dets.py --ours build/ours.json --ref build/ref.json
"""
import argparse
import json
import sys


def load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def iou(a, b):
    x1 = max(a["x1"], b["x1"])
    y1 = max(a["y1"], b["y1"])
    x2 = min(a["x2"], b["x2"])
    y2 = min(a["y2"], b["y2"])
    w, h = x2 - x1, y2 - y1
    if w <= 0 or h <= 0:
        return 0.0
    inter = w * h
    ua = (a["x2"] - a["x1"]) * (a["y2"] - a["y1"]) + (b["x2"] - b["x1"]) * (b["y2"] - b["y1"]) - inter
    return inter / ua if ua > 0 else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ours", required=True)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--iou", type=float, default=0.5)
    args = ap.parse_args()

    ours = load(args.ours)["detections"]
    ref = load(args.ref)["detections"]

    # greedy match: highest IoU first, same class
    pairs = []
    for i, a in enumerate(ours):
        for j, b in enumerate(ref):
            if a["cls"] != b["cls"]:
                continue
            v = iou(a, b)
            if v >= args.iou:
                pairs.append((v, i, j))
    pairs.sort(reverse=True)
    used_a, used_b, matched = set(), set(), []
    for v, i, j in pairs:
        if i in used_a or j in used_b:
            continue
        used_a.add(i)
        used_b.add(j)
        matched.append((v, ours[i], ref[j]))

    print(f"ours={len(ours)} ref={len(ref)} matched={len(matched)} (IoU >= {args.iou}, same class)")
    if not matched:
        print("  no matched pairs")
    else:
        dx = [abs(a["x1"] - b["x1"]) for _, a, b in matched]
        dy = [abs(a["y1"] - b["y1"]) for _, a, b in matched]
        dx2 = [abs(a["x2"] - b["x2"]) for _, a, b in matched]
        dy2 = [abs(a["y2"] - b["y2"]) for _, a, b in matched]
        ds = [abs(a["score"] - b["score"]) for _, a, b in matched]
        ious = [v for v, _, _ in matched]
        print(f"  coord  |d|: mean {sum(dx+dy+dx2+dy2)/ (4*len(matched)):.3f} px, max {max(dx+dy+dx2+dy2):.3f} px")
        print(f"  score  |d|: mean {sum(ds)/len(ds):.5f}, max {max(ds):.5f}")
        print(f"  IoU       : mean {sum(ious)/len(ious):.5f}, min {min(ious):.5f}")
        print("  per pair  :")
        for v, a, b in matched:
            print("    %-12s IoU %.4f | score %.4f vs %.4f (d=%.5f) | dxy %.2f %.2f %.2f %.2f"
                  % (a["name"], v, a["score"], b["score"], abs(a["score"] - b["score"]),
                     abs(a["x1"] - b["x1"]), abs(a["y1"] - b["y1"]), abs(a["x2"] - b["x2"]), abs(a["y2"] - b["y2"])))
    if len(ours) != len(matched) or len(ref) != len(matched):
        print(f"  unmatched: ours {len(ours)-len(matched)}, ref {len(ref)-len(matched)}")
    sys.exit(0)


if __name__ == "__main__":
    main()
