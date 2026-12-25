"""YOLOE's own class name for every object of an evaluation (scripts/eval_captions.py), as a scene-graph pipeline would get it.

An object's label is that of the YOLOE mask with the highest IoU with it, if at least 0.5; other objects get none.
python scripts/label_yoloe.py yoloe-26l-seg-pf.pt H_dam_v3 [--shard 0/3]  -> runs/compare/labels_yoloe[_0].json
(from the objects in runs/compare/H_dam_v3.jsonl; then: eval_captions.py I_hint_h:yoloe)
"""
import argparse
import json
from collections import defaultdict

import cv2
import numpy as np
from PIL import Image
from ultralytics import YOLOE

from smoldam.data.dataset import load_rows
from smoldam.data.views import decode_mask
from smoldam.paths import DATA, RUNS

ap = argparse.ArgumentParser()
ap.add_argument("weights")
ap.add_argument("run")
ap.add_argument("--shard", default="0/1")
ap.add_argument("--conf", type=float, default=0.3)
a = ap.parse_args()
k, n = map(int, a.shard.split("/"))
ids = {json.loads(x)["id"] for x in open(f"{RUNS}/compare/{a.run}.jsonl")}
by_image = defaultdict(list)
for r in load_rows(["COCOStuff", "LVIS", "OpenImages", "SAM", "Mapillary"], "val", suffix="_v3"):
    if r["id"] in ids:
        by_image[r["image"]].append(r)
model, out = YOLOE(a.weights), {}
for image in sorted(by_image)[k::n]:
    img = np.asarray(Image.open(f"{DATA}/{image}").convert("RGB"))
    res = model.predict(img[..., ::-1].copy(), conf=a.conf, iou=0.5, imgsz=640, verbose=False)[0]
    if res.masks is None:
        continue
    ms = res.masks.data.cpu().numpy() > 0.5
    h, w = ms.shape[1:]
    s = min(h / img.shape[0], w / img.shape[1])                     # the masks are letterboxed: same scale, centred
    nh, nw = round(img.shape[0] * s), round(img.shape[1] * s)
    y, x = (h - nh) // 2, (w - nw) // 2
    ms = ms[:, y:y + nh, x:x + nw].reshape(len(ms), -1)
    names = [str(res.names[int(c)]) for c in res.boxes.cls.cpu().numpy()]
    for r in by_image[image]:
        m = decode_mask(r["mask_rle"], r["saved_hw"]).astype(np.uint8)
        m = cv2.resize(m, (nw, nh), interpolation=cv2.INTER_NEAREST).ravel() > 0
        iou = (ms & m).sum(1) / np.maximum((ms | m).sum(1), 1)
        if iou.max() >= 0.5:
            out[r["id"]] = names[int(iou.argmax())]
json.dump(out, open(f"{RUNS}/compare/labels_yoloe{'' if n == 1 else f'_{k}'}.json", "w"))
print(f"shard {k}/{n}: {len(by_image)} images in all, {len(out)} objects with a label")
