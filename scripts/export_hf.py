"""Export the objects, masks and both short-caption versions as one table per subset, for Hugging Face.

One row per DAM object: id, subset, image_id (DAM's image key, the file stem in its tars), category, mask_rle (COCO RLE at
the original image size), split (the image-level train/val split used for training), short_v1 / reject_v1, short_v3 / reject_v3.
No images and no DAM long captions. Writes <out>/data/<subset>.jsonl.gz.

python scripts/export_hf.py --out $SMOLDAM_DATA/hf_export
"""
import argparse
import gzip
import json
import os
from collections import Counter

from smoldam.data.dataset import split_of
from smoldam.paths import DATA, RUNS

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--checked-run", default="E_xattn", help="run whose text_check_v2.jsonl lists the objects whose text was checked")
a = ap.parse_args()
os.makedirs(f"{a.out}/data", exist_ok=True)
checked = {json.loads(l)["id"] for l in open(f"{RUNS}/{a.checked_run}/text_check_v2.jsonl")}
stat = Counter()
for sub in ["COCOStuff", "LVIS", "OpenImages", "SAM", "Mapillary"]:
    v1 = {r["id"]: r for r in map(json.loads, open(f"{DATA}/ann/short_{sub}.jsonl"))}
    v3 = {r["id"]: r for r in map(json.loads, open(f"{DATA}/ann/short_{sub}_v3.jsonl"))}
    n = 0
    with gzip.open(f"{a.out}/data/{sub}.jsonl.gz", "wt", compresslevel=6) as f:
        for r in map(json.loads, open(f"{DATA}/ann/dam_{sub}.jsonl")):
            i = r["id"]
            s1, s3 = v1[i], v3[i]
            reject3 = s3["reject"]
            if reject3 is None and '"' in s3["short"] and i not in checked:   # quoted text that no model checked (not used in training)
                reject3 = "text not verified"
                stat["text not verified"] += 1
            f.write(json.dumps({
                "id": i, "subset": sub, "image_id": os.path.splitext(os.path.basename(r["image"]))[0], "category": r["category"],
                "mask_rle": r["mask_rle"], "split": split_of(r["image"]),
                "short_v1": s1["short"], "reject_v1": s1["reject"], "short_v3": s3["short"], "reject_v3": reject3}) + "\n")
            n += 1
            stat[sub] += 1
            stat["val"] += split_of(r["image"]) == "val"
            stat["ok_v1"] += s1["reject"] is None
            stat["ok_v3"] += reject3 is None
    assert n == len(v1) == len(v3), (sub, n, len(v1), len(v3))
    print(sub, n, flush=True)
print(dict(stat))
