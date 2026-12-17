import glob, os, sys, time
sys.path.insert(0, "python")
import numpy as np
from PIL import Image
import yolocpp
folder = r"C:\Users\admin\Pictures"
paths = sorted(set(sum([glob.glob(os.path.join(folder, "**", e), recursive=True) for e in ("*.jpg","*.png")], [])))
imgs = []
for p in paths:
    try:
        a = np.asarray(Image.open(p).convert("RGB").resize((640,640), Image.BILINEAR))
        imgs.append(np.ascontiguousarray(a[:,:,::-1]))
    except Exception: pass
print(f"images={len(imgs)}")
for dev, f16 in ((1,False),(1,True),(0,False),(0,True)):
    m = yolocpp.YOLO("models/yolov8n.pt", backend="vulkan", device=dev, fp16=f16)
    m(imgs[:1])
    best = None
    for _ in range(2):
        t0=time.perf_counter(); r=m(imgs); dt=time.perf_counter()-t0
        best = dt if best is None else min(best,dt)
    print(f"  dev{dev} fp16={int(f16)}  {best/len(imgs)*1000:7.2f} ms/img  {len(imgs)/best:6.2f} img/s  dets={sum(len(x.boxes) for x in r)}")
