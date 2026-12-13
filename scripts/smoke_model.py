"""Smoke test: one COCOStuff object -> views -> forward/backward for each fusion mode -> greedy caption."""
import json
import sys

import numpy as np
import torch
from PIL import Image

from smoldam.data.views import decode_mask, make_views
from smoldam.model import SmolDAM
from smoldam.paths import DATA

rows = [json.loads(l) for _, l in zip(range(4), open(f"{DATA}/ann/dam_COCOStuff.jsonl"))]
px, mk = [], []
for r in rows:
    img = np.asarray(Image.open(f"{DATA}/{r['image']}").convert("RGB"))
    m = decode_mask(r["mask_rle"], r["saved_hw"])
    p, k = make_views(img, m)
    px.append(p); mk.append(k)
    print(r["category"], img.shape, "mask px", m.sum(), "view mask frac", k.float().mean((1, 2)).tolist())
px, mk = torch.stack(px).cuda(), torch.stack(mk).cuda()
targets = [r["category"] for r in rows]
for fusion in sys.argv[1:] or ["late", "early", "none"]:
    torch.cuda.reset_peak_memory_stats()
    model = SmolDAM(fusion=fusion).cuda()
    n = sum(p.numel() for p in model.trainable())
    with torch.autocast("cuda", dtype=torch.float16):
        loss = model(px, mk, targets)
    loss.backward()
    g = [p.grad for p in model.trainable() if p.grad is not None]
    print(f"{fusion}: trainable {n / 1e6:.2f}M, loss {loss.item():.3f}, params with grad {len(g)}, "
          f"peak mem {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")
    with torch.autocast("cuda", dtype=torch.float16):
        print("  zero-shot:", model.generate(px, mk, 16))
    del model
    torch.cuda.empty_cache()
