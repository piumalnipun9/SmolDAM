"""Demo video: YOLOE's object names next to SmolDAM's captions for the same masks, on held-out validation images.

python scripts/make_demo_video.py scan   --out DIR [--subset Mapillary] [--limit 120] [--run H_dam_v3 | --hub piumalnipun/SmolDAM]
python scripts/make_demo_video.py render --out DIR --picks id1,id2,... [--mp4 demo.mp4]

scan:   YOLOE (prompt-free) boxes -> SAM 2.1 masks -> SmolDAM captions with confidences, for validation images of one DAM subset
        (split by image hash, so the models never saw them). Writes DIR/scan.pkl and DIR/preview/<image id>.jpg.
render: draws the picked images (objects appear one by one; YOLOE's name left, SmolDAM's caption right) and encodes DIR/<mp4>.
"""
import argparse
import json
import os
import pickle
import random
import re
import subprocess
import time

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from pycocotools import mask as mask_utils

from smoldam.paths import DATA, RUNS   # render needs only these imports: it runs without torch, on scan.pkl + the images

ap = argparse.ArgumentParser()
ap.add_argument("stage", choices=["scan", "render"])
ap.add_argument("--out", required=True)
ap.add_argument("--subset", default="Mapillary")
ap.add_argument("--limit", type=int, default=120, help="validation images to scan")
ap.add_argument("--run", default="H_dam_v3")
ap.add_argument("--hub", help="load the run from this Hugging Face repo instead of runs/")
ap.add_argument("--det", default="yoloe-26x-seg-pf.pt")
ap.add_argument("--sam", default="sam2.1_l.pt")
ap.add_argument("--max-objects", type=int, default=20, help="captioned per image: the largest ones")
ap.add_argument("--picks", help="comma-separated image ids (use --picks=... when the first starts with a dash)")
ap.add_argument("--mp4", default="demo.mp4")
ap.add_argument("--fps", type=int, default=15)
a = ap.parse_args()
os.makedirs(f"{a.out}/preview", exist_ok=True)
W, H, HEAD, FOOT = 1024, 576, 60, 44
COLORS = [(230, 70, 70), (60, 130, 245), (40, 180, 90), (245, 160, 30), (170, 80, 230), (0, 180, 200), (235, 70, 170), (140, 200, 40)]
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
font = lambda n: ImageFont.truetype(FONT, n) if os.path.exists(FONT) else ImageFont.load_default(n)


def scan():
    import torch
    from ultralytics import SAM, YOLO
    from smoldam.data.dataset import split_of
    from smoldam.data.views import make_views
    from smoldam.infer import caption, quote_conf, whole_objects
    from smoldam.model import SmolDAM
    rows = {}
    for r in map(json.loads, open(f"{DATA}/ann/dam_{a.subset}.jsonl")):
        if split_of(r["image"]) == "val":
            rows.setdefault(r["image"], r["image"])
    images = sorted(rows)
    random.Random(0).shuffle(images)
    images = images[:a.limit]
    print(f"{len(images)} validation images of {a.subset}", flush=True)
    model, cfg = SmolDAM.from_hub(a.hub, a.run) if a.hub else SmolDAM.from_run(f"{RUNS}/{a.run}")
    model = model.cuda().eval()
    det, sam, out, t0 = YOLO(a.det), SAM(a.sam), {}, time.time()
    for n, rel in enumerate(images):
        img = Image.open(f"{DATA}/{rel}").convert("RGB")
        arr = np.asarray(img)
        r = det.predict(img, conf=0.25, iou=0.6, agnostic_nms=True, verbose=False)[0]
        if r.boxes is None or not len(r.boxes):
            continue
        boxes = r.boxes.xyxy.cpu().numpy()
        masks = sam.predict(img, bboxes=boxes, verbose=False)[0].masks.data.cpu().numpy().astype(bool)
        keep = [i for i in whole_objects(masks, 0.8) if masks[i].mean() >= 0.0015]
        keep = sorted(keep, key=lambda i: -masks[i].sum())[:a.max_objects]
        objs = []
        for i in keep:
            px, mk = make_views(arr, masks[i], full=not cfg.get("no_full_view", False))
            with torch.autocast("cuda", dtype=torch.float16):
                c = caption(model, px[None].cuda(), mk[None].cuda())
            rle = mask_utils.encode(np.asfortranarray(masks[i].astype(np.uint8)))
            rle["counts"] = rle["counts"].decode()
            objs.append({"yolo": r.names[int(r.boxes.cls[i])], "yolo_conf": float(r.boxes.conf[i]), "rle": rle,
                         "area": float(masks[i].mean()), "box": [float(x) for x in boxes[i]], **c,
                         "qconf": quote_conf(c["tokens"]), "quoted": '"' in c["caption"]})
        out[rel] = {"size": img.size, "objects": objs}
        if (n + 1) % 10 == 0:
            print(f"{n + 1}/{len(images)} {time.time() - t0:.0f}s", flush=True)
            pickle.dump(out, open(f"{a.out}/scan.pkl", "wb"))
    pickle.dump(out, open(f"{a.out}/scan.pkl", "wb"))
    for rel, d in out.items():
        sel = select(d["objects"])
        Image.fromarray(np.asarray(pair(Image.open(f"{DATA}/{rel}").convert("RGB"), sel, len(sel)))).save(
            f"{a.out}/preview/{os.path.splitext(os.path.basename(rel))[0]}.jpg", quality=80)
    rows = []
    for rel, d in out.items():
        q = [o for o in d["objects"] if o["quoted"]]
        rows.append((len([o for o in q if min(o["qconf"] or [0]) >= 0.7]), len(q), len(d["objects"]), os.path.basename(rel)))
    print("confident quotes | quotes | objects | image  (best first)")
    for r in sorted(rows, reverse=True)[:40]:
        print(*r)


def select(objs, n_plain=6, n_text=3):
    """The objects to show: the largest plain ones and up to n_text objects whose caption quotes text, largest first."""
    text = sorted([o for o in objs if o["quoted"] and o["area"] >= 0.0008], key=lambda o: -o["area"])[:n_text]
    plain = [o for o in sorted(objs, key=lambda o: -o["area"]) if not o["quoted"] and o["area"] >= 0.004 and o not in text][:n_plain]
    return sorted(text + plain, key=lambda o: -o["area"])


def label_boxes(draw, items, f, placed):
    """Draw (anchor_xy, [(text, colour), ...], colour) labels, shifted down when they would cover an earlier one."""
    for (x, y), parts, col in items:
        w = sum(draw.textlength(t, font=f) for t, _ in parts) + 14
        h = f.size + 10
        x = min(max(x - w / 2, 4), W - w - 4)
        y = min(max(y - h / 2, 4), H - h - 4)
        for _ in range(14):
            if not any(x < px + pw and px < x + w and y < py + ph and py < y + h for px, py, pw, ph in placed):
                break
            y = y + h + 2 if y + 2 * h + 6 < H else max(4, y - 3 * h)
        placed.append((x, y, w, h))
        draw.rounded_rectangle([x, y, x + w, y + h], 6, fill=(18, 18, 22), outline=col, width=2)
        cx = x + 7
        for t, c in parts:
            draw.text((cx, y + 4), t, font=f, fill=c)
            cx += draw.textlength(t, font=f)


def panel(img, objs, k, side):
    """One 1024x576 panel: the image fitted in, the first k objects tinted and labelled."""
    s = min(W / img.width, H / img.height)
    iw, ih = round(img.width * s), round(img.height * s)
    ox, oy = (W - iw) // 2, (H - ih) // 2
    canvas = Image.new("RGB", (W, H), (24, 24, 28))
    base = np.asarray(img.resize((iw, ih), Image.BICUBIC)).astype(np.float32)
    anchors = []
    for i, o in enumerate(objs[:k]):
        m = mask_utils.decode({"size": [img.height, img.width], "counts": o["rle"]["counts"].encode()})
        m = np.asarray(Image.fromarray(m * 255).resize((iw, ih), Image.NEAREST)) > 127
        base[m] = 0.55 * base[m] + 0.45 * np.array(COLORS[i % len(COLORS)])
        ys, xs = np.nonzero(m)
        anchors.append((ox + float(xs.mean()), oy + float(ys.mean())) if len(xs) else (W / 2, H / 2))
    canvas.paste(Image.fromarray(base.astype(np.uint8)), (ox, oy))
    d, f, items = ImageDraw.Draw(canvas), font(19), []
    for i, o in enumerate(objs[:k]):
        col = COLORS[i % len(COLORS)]
        if side == "yolo":
            items.append((anchors[i], [(o["yolo"], (255, 255, 255))], col))
        else:
            qc, parts, j = o["qconf"], [], 0
            for t in re.split(r'("[^"]*")', o["caption"]):
                if t.startswith('"'):   # quoted text: yellow when the model is sure (lowest token probability >= 0.7), else orange
                    parts.append((t, (255, 215, 60) if j < len(qc) and qc[j] >= 0.7 else (255, 125, 40)))
                    j += 1
                elif t:
                    parts.append((t, (255, 255, 255)))
            items.append((anchors[i], parts + [(f"  {o['conf']:.2f}", (150, 155, 165))], col))
    label_boxes(d, items, f, [])
    return canvas


def pair(img, objs, k):
    """Full frame: header, YOLOE panel | SmolDAM panel, credit line."""
    frame = Image.new("RGB", (2 * W + 4, HEAD + H + FOOT), (12, 12, 15))
    d = ImageDraw.Draw(frame)
    d.text((16, 10), "YOLOE-26x, prompt-free", font=font(26), fill=(255, 255, 255))
    d.text((16, 38), "its class name for each mask", font=font(15), fill=(150, 155, 165))
    d.text((W + 20, 10), "SmolDAM (H_dam_v3)", font=font(26), fill=(255, 255, 255))
    d.text((W + 20, 38), "caption and confidence; quoted text: yellow = sure, orange = unsure", font=font(15), fill=(150, 155, 165))
    frame.paste(panel(img, objs, k, "yolo"), (0, HEAD))
    frame.paste(panel(img, objs, k, "smol"), (W + 4, HEAD))
    d.text((16, HEAD + H + 12), "Same SAM 2.1 masks on both sides. Held-out Mapillary Vistas images (CC BY-NC-SA 4.0), not used in training.",
           font=font(15), fill=(150, 155, 165))
    return frame


def card(lines, small=()):
    frame = Image.new("RGB", (2 * W + 4, HEAD + H + FOOT), (12, 12, 15))
    d = ImageDraw.Draw(frame)
    y = 200
    for t in lines:
        d.text((frame.width / 2, y), t, font=font(46), fill=(255, 255, 255), anchor="mm")
        y += 70
    y += 30
    for t in small:
        d.text((frame.width / 2, y), t, font=font(24), fill=(150, 155, 165), anchor="mm")
        y += 40
    return frame


def render():
    scan_data = pickle.load(open(f"{a.out}/scan.pkl", "rb"))
    by_stem = {os.path.splitext(os.path.basename(r))[0]: r for r in scan_data}
    os.makedirs(f"{a.out}/frames", exist_ok=True)
    seq = []

    def add(img, secs, name):
        path = f"{a.out}/frames/{name}.png"
        img.save(path)
        seq.append((path, secs))

    picks = a.picks.split(",")
    add(card(["SmolDAM", "short names for scene-graph objects"],
             ["Object names from a prompt-free detector (YOLOE) next to SmolDAM captions, on the same masks",
              f"{len(picks)} of {len(scan_data)} held-out street images, picked to show readable text. One misread is included."]),
        4.0, "000_intro")
    for n, stem in enumerate(picks):
        rel = by_stem[stem]
        img, objs = Image.open(f"{DATA}/{rel}").convert("RGB"), select(scan_data[rel]["objects"])
        add(pair(img, objs, 0), 0.5, f"{n + 1:03d}_0")
        for k in range(1, len(objs) + 1):
            add(pair(img, objs, k), 0.35 if k < len(objs) else 2.2, f"{n + 1:03d}_{k}")
    add(card(["SmolDAM", "github.com/piumalnipun9/SmolDAM", "huggingface.co/piumalnipun/SmolDAM"],
             ["Images: Mapillary Vistas, CC BY-NC-SA 4.0. This video is shared under the same licence."]), 3.5, "999_outro")
    lst = f"{a.out}/frames.txt"
    with open(lst, "w") as f:
        for p, secs in seq:
            f.write(f"file '{p}'\nduration {secs}\n")
        f.write(f"file '{seq[-1][0]}'\n")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", lst, "-vf", f"fps={a.fps},format=yuv420p",
                    "-c:v", "libx264", "-crf", "24", "-preset", "slow", "-movflags", "+faststart", f"{a.out}/{a.mp4}"], check=True)
    print(f"{a.out}/{a.mp4}: {os.path.getsize(f'{a.out}/{a.mp4}') / 2**20:.1f} MiB, {sum(s for _, s in seq):.0f} s", flush=True)


scan() if a.stage == "scan" else render()
