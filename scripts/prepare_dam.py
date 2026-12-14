"""Convert one downloaded DAM subset into SmolDAM's storage format.

Images: each image saved once, longer side cut to --max-side (default 1024), JPEG q90:
        $SMOLDAM_DATA/data/images/dam/<subset>/<img_id>.jpg
Annots: one JSON line per object (masks stay as RLE at the original image size; crops are cut when loading):
        $SMOLDAM_DATA/data/ann/dam_<subset>.jsonl
        {"id", "subset", "image", "orig_hw", "saved_hw", "category", "caption_long", "mask_rle"}

Nothing is filtered here (object/part/stuff filtering is a later step), so this conversion keeps every annotation.
With --delete-raw the subset's tar files are deleted, but only after every image in the annotations has been saved.

Usage: python scripts/prepare_dam.py COCOStuff [LVIS ...] [--delete-raw] [--workers 12]
"""
import argparse
import io
import json
import os
import shutil
import tarfile
from collections import defaultdict
from multiprocessing import Pool

from PIL import Image

from smoldam.paths import DATA, RAW

Image.MAX_IMAGE_PIXELS = None


def convert_tar(job):
    tar_path, out_dir, max_side = job
    sizes = {}
    with tarfile.open(tar_path) as tf:
        for m in tf:
            if not m.name.endswith((".jpg", ".jpeg", ".png")):
                continue
            img_id = os.path.splitext(os.path.basename(m.name))[0]
            dst = f"{out_dir}/{img_id}.jpg"
            im = Image.open(io.BytesIO(tf.extractfile(m).read()))
            orig = (im.height, im.width)
            if os.path.exists(dst):  # re-run: keep the earlier conversion
                with Image.open(dst) as done:
                    sizes[img_id] = (orig, (done.height, done.width))
                continue
            im = im.convert("RGB")
            s = max_side / max(im.size)
            if s < 1:
                im = im.resize((round(im.width * s), round(im.height * s)), Image.BICUBIC)
            im.save(dst + ".part", "JPEG", quality=90)
            os.replace(dst + ".part", dst)
            sizes[img_id] = (orig, (im.height, im.width))
    return sizes


def prepare(subset, max_side, workers, delete_raw):
    src = f"{RAW}/dam/{subset}"
    out_img = f"{DATA}/images/dam/{subset}"
    os.makedirs(out_img, exist_ok=True)
    os.makedirs(f"{DATA}/ann", exist_ok=True)
    ann = json.load(open(f"{src}/annotations.json"))
    tars = sorted(f"{src}/images/{t}" for t in os.listdir(f"{src}/images") if t.endswith(".tar"))
    print(f"{subset}: {len(ann)} images, {sum(map(len, ann.values()))} objects, {len(tars)} tars", flush=True)

    sizes = {}
    with Pool(workers) as pool:
        for i, s in enumerate(pool.imap_unordered(convert_tar, [(t, out_img, max_side) for t in tars])):
            sizes.update(s)
            if (i + 1) % 20 == 0 or i + 1 == len(tars):
                print(f"  {i + 1}/{len(tars)} tars, {len(sizes)} images", flush=True)

    missing = [k for k in ann if k not in sizes]
    # ann_id is unique per subset in most DAM subsets, but Mapillary numbers objects per image: add the image id
    ann_ids = [a["ann_id"] for objs in ann.values() for a in objs]
    per_image = len(set(ann_ids)) < len(ann_ids)
    n = 0
    with open(f"{DATA}/ann/dam_{subset}.jsonl.part", "w") as f:
        for img_id, objs in ann.items():
            if img_id not in sizes:
                continue
            orig, saved = sizes[img_id]
            for a in objs:
                f.write(json.dumps({
                    "id": f"{subset}/{img_id}_{a['ann_id']}" if per_image else f"{subset}/{a['ann_id']}", "subset": subset,
                    "image": f"images/dam/{subset}/{img_id}.jpg",
                    "orig_hw": list(orig), "saved_hw": list(saved),
                    "category": a["category"], "caption_long": a["caption"], "mask_rle": a["mask_rle"],
                }) + "\n")
                n += 1
    os.replace(f"{DATA}/ann/dam_{subset}.jsonl.part", f"{DATA}/ann/dam_{subset}.jsonl")
    print(f"{subset}: wrote {n} objects; {len(missing)} images missing from the tars", flush=True)
    if delete_raw:
        if missing:
            print(f"{subset}: NOT deleting raw tars, {len(missing)} images are missing", flush=True)
        else:
            shutil.rmtree(f"{src}/images")
            print(f"{subset}: deleted raw tars", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("subsets", nargs="+")
    ap.add_argument("--max-side", type=int, default=1024)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--delete-raw", action="store_true")
    a = ap.parse_args()
    for s in a.subsets:
        prepare(s, a.max_side, a.workers, a.delete_raw)
