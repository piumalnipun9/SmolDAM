"""SAM subset of the DAM data is 581 GB (1,979 tars), too big for the HDD. Take tars [start, end) in chunks:
download a chunk, convert its images (as prepare_dam.py does), delete the chunk, repeat. Keeps peak disk use small.

At the end (and after every chunk) the jsonl for all images converted so far is rewritten:
    $SMOLDAM_DATA/data/ann/dam_SAM.jsonl

Usage: python scripts/stream_sam.py --start 0 --end 300 [--chunk 20]
"""
import argparse
import json
import os
import shutil
from multiprocessing import Pool

from huggingface_hub import hf_hub_download, snapshot_download

from smoldam.paths import DATA, RAW
from scripts.prepare_dam import convert_tar

REPO, SUB = "nvidia/describe-anything-dataset", "SAM"

ap = argparse.ArgumentParser()
ap.add_argument("--start", type=int, default=0)
ap.add_argument("--end", type=int, default=300)
ap.add_argument("--chunk", type=int, default=20)
ap.add_argument("--workers", type=int, default=10)
ap.add_argument("--max-side", type=int, default=1024)
a = ap.parse_args()

raw = f"{RAW}/dam"
out_img = f"{DATA}/images/dam/{SUB}"
os.makedirs(out_img, exist_ok=True)
sizes_path = f"{DATA}/ann/.sam_sizes.json"
sizes = json.load(open(sizes_path)) if os.path.exists(sizes_path) else {}
done_tars = set(sizes.pop("__tars__", []))
ann = json.load(open(hf_hub_download(REPO, f"{SUB}/annotations.json", repo_type="dataset", local_dir=raw)))
print(f"SAM annotations: {len(ann)} images, {sum(map(len, ann.values()))} objects", flush=True)


def write_jsonl():
    n = 0
    with open(f"{DATA}/ann/dam_{SUB}.jsonl.part", "w") as f:
        for img_id, (orig, saved) in sizes.items():
            for o in ann.get(img_id, []):
                f.write(json.dumps({"id": f"{SUB}/{o['ann_id']}", "subset": SUB, "image": f"images/dam/{SUB}/{img_id}.jpg",
                                    "orig_hw": list(orig), "saved_hw": list(saved), "category": o["category"],
                                    "caption_long": o["caption"], "mask_rle": o["mask_rle"]}) + "\n")
                n += 1
    os.replace(f"{DATA}/ann/dam_{SUB}.jsonl.part", f"{DATA}/ann/dam_{SUB}.jsonl")
    json.dump({**sizes, "__tars__": sorted(done_tars)}, open(sizes_path, "w"))
    return n


for c0 in range(a.start, a.end, a.chunk):
    names = [f"{i:08d}.tar" for i in range(c0, min(c0 + a.chunk, a.end)) if f"{i:08d}.tar" not in done_tars]
    if not names:
        continue
    snapshot_download(REPO, repo_type="dataset", allow_patterns=[f"{SUB}/images/{n}" for n in names],
                      local_dir=raw, max_workers=8)
    paths = [f"{raw}/{SUB}/images/{n}" for n in names if os.path.exists(f"{raw}/{SUB}/images/{n}")]
    with Pool(a.workers) as pool:
        for s in pool.imap_unordered(convert_tar, [(p, out_img, a.max_side) for p in paths]):
            sizes.update(s)
    for p in paths:
        os.remove(p)
    done_tars.update(os.path.basename(p) for p in paths)
    n = write_jsonl()
    print(f"tars {c0}..{c0 + len(names) - 1}: {len(sizes)} images, {n} objects so far", flush=True)
shutil.rmtree(f"{raw}/.cache/huggingface/download/{SUB}", ignore_errors=True)
print("done", flush=True)
