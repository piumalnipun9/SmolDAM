"""Caption every object in some images with several trained runs: YOLOE boxes -> SAM 2.1 masks -> SmolDAM captions.

python scripts/infer_images.py --images a.jpg b.jpg --runs A_late C_early --out <dir> [--det yoloe.pt] [--conf 0.25]

Writes <out>/captions.json and <out>/<image>_objects.jpg (numbered masks). A run without weights_final.pt uses its
latest checkpoint. `conf` = geometric mean of the caption's token probabilities.
"""
import argparse
import glob
import json
import math
import os
import re

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from ultralytics import SAM, YOLO

from smoldam.data.views import make_views
from smoldam.model import SmolDAM
from smoldam.paths import RUNS

ap = argparse.ArgumentParser()
ap.add_argument("--images", nargs="+", required=True)
ap.add_argument("--runs", nargs="+", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--det", default="yoloe-26x-seg-pf.pt")
ap.add_argument("--sam", default="sam2.1_l.pt")
ap.add_argument("--conf", type=float, default=0.25)
ap.add_argument("--inside", type=float, default=0.8,
                help="drop an object when this share of its mask lies in a bigger one (parts, duplicates); 1.01 = keep all")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
COLORS = [(230, 60, 60), (40, 120, 240), (30, 170, 80), (240, 150, 20), (160, 60, 220), (0, 170, 190), (220, 60, 160)]


def whole_objects(masks, thr):
    """Indices of masks that are not mostly inside a bigger kept mask, in the original order."""
    keep = []
    for i in sorted(range(len(masks)), key=lambda i: -masks[i].sum()):
        if masks[i].any() and all((masks[i] & masks[j]).sum() / masks[i].sum() < thr for j in keep):
            keep.append(i)
    return sorted(keep)


def weights(run):
    final = f"{RUNS}/{run}/weights_final.pt"
    if os.path.exists(final):
        return final
    return max(glob.glob(f"{RUNS}/{run}/weights_*.pt"), key=lambda p: int(re.findall(r"_(\d+)\.pt", p)[0]))


@torch.no_grad()
def caption(model, px, mk, n=32):
    emb, att, _ = model.build(model.encode(px, mk), None)
    out, toks = model.lm(inputs_embeds=emb, attention_mask=att, use_cache=True), []
    for _ in range(n):
        p, t = model.lm_head(out.last_hidden_state[:, -1]).float().softmax(-1).max(-1)
        if t.item() == model.eos_id:
            break
        toks.append((t.item(), p.item()))
        att = torch.cat([att, att.new_ones(1, 1)], 1)
        out = model.lm(inputs_embeds=model._embed(t[:, None]), attention_mask=att, past_key_values=out.past_key_values,
                       use_cache=True)
    conf = math.exp(sum(math.log(max(p, 1e-9)) for _, p in toks) / max(len(toks), 1))
    return {"caption": model.tok.decode([t for t, _ in toks]).strip(), "conf": round(conf, 3),
            "tokens": [[model.tok.decode([t]), round(p, 3)] for t, p in toks]}


det, sam, objects = YOLO(a.det), SAM(a.sam), []
for path in a.images:
    img = Image.open(path).convert("RGB")
    r = det.predict(img, conf=a.conf, iou=0.6, agnostic_nms=True, verbose=False)[0]
    boxes = r.boxes.xyxy.cpu().numpy()
    if not len(boxes):
        print("no detections:", path)
        continue
    masks = sam.predict(img, bboxes=boxes, verbose=False)[0].masks.data.cpu().numpy().astype(bool)
    assert len(masks) == len(boxes) and masks.shape[1:] == (img.height, img.width), masks.shape
    keep = whole_objects(masks, a.inside)
    print(f"{path}: {len(masks)} detections, {len(keep)} whole objects; dropped",
          [r.names[int(r.boxes.cls[i])] for i in range(len(masks)) if i not in keep])
    r, boxes, masks = r[keep], boxes[keep], masks[keep]
    over, stem = np.asarray(img).astype(float), os.path.splitext(os.path.basename(path))[0]
    for i, (b, m) in enumerate(zip(boxes, masks)):
        over[m] = 0.55 * over[m] + 0.45 * np.array(COLORS[i % len(COLORS)])
        objects.append({"image": stem, "n": i + 1, "det": r.names[int(r.boxes.cls[i])],
                        "det_conf": round(float(r.boxes.conf[i]), 3), "box": [round(float(x)) for x in b],
                        "mask_frac": round(float(m.mean()), 4), "captions": {}, "_": (np.asarray(img), m)})
    vis = Image.fromarray(over.astype(np.uint8))
    d, font = ImageDraw.Draw(vis), ImageFont.load_default(32)
    for i, b in enumerate(boxes):
        d.rectangle([float(x) for x in b], outline=COLORS[i % len(COLORS)], width=3)
        d.text((float(b[0]) + 6, float(b[1]) + 4), str(i + 1), fill="white", font=font, stroke_width=3, stroke_fill="black")
    vis.save(f"{a.out}/{stem}_objects.jpg")
del det, sam

used = {}
for run in a.runs:
    cfg, w = json.load(open(f"{RUNS}/{run}/args.json")), weights(run)
    used[run] = os.path.basename(w)
    model = SmolDAM(cfg["base"], cfg["fusion"], cfg["lora_r"], context=cfg.get("context", "concat"))
    sd = torch.load(w, map_location="cpu")
    res = model.load_state_dict(sd, strict=False)
    need = {n for n, p in model.named_parameters() if p.requires_grad}
    assert not res.unexpected_keys and need <= set(sd), (res.unexpected_keys, need - set(sd))
    model = model.cuda().eval()
    for o in objects:
        px, mk = make_views(*o["_"], full=not cfg.get("no_full_view", False))
        with torch.autocast("cuda", dtype=torch.float16):
            o["captions"][run] = caption(model, px[None].cuda(), mk[None].cuda())
    del model
    torch.cuda.empty_cache()
for o in objects:
    del o["_"]
json.dump({"weights": used, "objects": objects}, open(f"{a.out}/captions.json", "w"), indent=1)
print(used)
for o in objects:
    print(f"\n{o['image']} #{o['n']} detector: {o['det']} ({o['det_conf']}) box {o['box']} mask {o['mask_frac']:.1%}")
    for run, c in o["captions"].items():
        print(f"  {run:9s} {c['conf']:.2f}  {c['caption']}")
