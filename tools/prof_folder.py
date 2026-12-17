import cProfile, glob, os, pstats, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "python"))
import numpy as np
from PIL import Image
import yolocpp

folder = r"C:\Users\admin\Pictures"
paths = sorted(set(sum([glob.glob(os.path.join(folder, "**", e), recursive=True)
                        for e in ("*.jpg", "*.png", "*.jpeg")], [])))
imgs = []
for p in paths:
    try:
        a = np.asarray(Image.open(p).convert("RGB").resize((640, 640), Image.BILINEAR))
        imgs.append(np.ascontiguousarray(a[:, :, ::-1]))
    except Exception:
        pass
print(f"images={len(imgs)}")
for backend, dev in (("vulkan", 1),):
    m = yolocpp.YOLO("models/yolov8n.pt", backend=backend, device=dev)
    m(imgs[:1])
    pr = cProfile.Profile()
    pr.enable(); m(imgs); pr.disable()
    st = pstats.Stats(pr)
    st.sort_stats("tottime").print_stats(8)
