"""Training data: DAM objects with their short targets, cut into views on the fly.

Objects are kept when their short target passed the rewrite checks and their category is a whole object or a
surface (walls, floors and ceilings stay). Body parts are dropped. Split: by image, hashed, so no image is in both.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import re

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from smoldam.data.views import decode_mask, make_views
from smoldam.paths import DATA

PART_CATEGORIES = {  # parts of a person or animal, not objects for the scene graph
    "ear", "nose", "eye", "mouth", "hand", "foot", "face", "hair", "arm", "leg", "head", "beard",
    "human ear", "human nose", "human eye", "human mouth", "human hand", "human foot", "human face", "human hair",
    "human arm", "human leg", "human head", "human beard", "human body", "tail", "paw", "wing",
}


def split_of(image: str, val_frac: float = 0.02) -> str:
    h = int(hashlib.md5(image.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    return "val" if h < val_frac else "train"


def load_rows(subsets, split: str, min_mask_px: int = 64, suffix: str = ""):
    rows = []
    for s in subsets:
        short_path = f"{DATA}/ann/short_{s}{suffix}.jsonl"
        if not os.path.exists(short_path):
            print(f"skip {s}: no short targets yet")
            continue
        short = {}
        for l in open(short_path):
            r = json.loads(l)
            if r["reject"] is None:
                short[r["id"]] = r["short"]
        for l in open(f"{DATA}/ann/dam_{s}.jsonl"):
            r = json.loads(l)
            if r["id"] not in short or r["category"].lower() in PART_CATEGORIES or split_of(r["image"]) != split:
                continue
            area = r["mask_rle"].get("area")
            if area is not None and area < min_mask_px:
                continue
            r["short"] = short[r["id"]]
            del r["caption_long"]
            rows.append(r)
    return rows


def clean_label(c: str) -> str:
    """Dataset category -> a detector-style label: 'car (automobile)' -> 'car', 'Traffic Sign (Front)' -> 'traffic sign'."""
    c = re.sub(r"\s*\([^)]*\)", "", c).replace(" - ", " ").replace("_", " ")
    return re.sub(r"\s+", " ", c).strip().lower()


class PackedRows:
    """Rows kept as one JSON byte array plus offsets. A list of ~700k dicts gets copied page by page into every
    DataLoader worker (reference counts touch it); one numpy buffer stays shared."""

    def __init__(self, rows):
        blobs = [json.dumps(r).encode() for r in rows]
        self.off = np.cumsum([0] + [len(b) for b in blobs], dtype=np.int64)
        self.buf = np.frombuffer(b"".join(blobs), dtype=np.uint8)

    def __len__(self):
        return len(self.off) - 1

    def __getitem__(self, i):
        return json.loads(self.buf[self.off[i]:self.off[i + 1]].tobytes())


class ObjectCaptions(Dataset):
    def __init__(self, rows, train: bool = True, full_view: bool = True, hints: tuple[float, float] | None = None):
        """hints=(p_true, p_wrong): give the detector label of the object (its cleaned dataset category) with p_true,
        a label of another object with p_wrong, nothing otherwise. Validation draws the same mix, fixed per object."""
        self.rows, self.train, self.full, self.hints = PackedRows(rows), train, full_view, hints
        if hints:
            self.labels = sorted({clean_label(r["category"]) for r in map(self.rows.__getitem__, range(0, len(self.rows), 7))})

    def hint_for(self, r):
        rng = random if self.train else random.Random(r["id"])
        u = rng.random()
        if u < self.hints[0]:
            return clean_label(r["category"])
        if u < self.hints[0] + self.hints[1]:
            true = clean_label(r["category"])
            return next(l for l in (rng.choice(self.labels) for _ in range(20)) if l != true)
        return None

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        img = np.asarray(Image.open(f"{DATA}/{r['image']}").convert("RGB"))
        m = decode_mask(r["mask_rle"], r["saved_hw"])
        ctx = random.uniform(0.15, 0.5) if self.train else 0.3   # no flips: they would mirror any text
        px, mk = make_views(img, m, ctx, self.full)
        if self.hints:
            return px, mk, r["short"], r["id"], self.hint_for(r)
        return px, mk, r["short"], r["id"]


def collate(batch):
    """(pixels, masks, targets, ids), plus the hints when the dataset gives them."""
    cols = list(zip(*batch))
    return (torch.stack(cols[0]), torch.stack(cols[1]), *map(list, cols[2:]))
