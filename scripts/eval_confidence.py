"""Greedy captions with per-token probabilities on val objects (all with quoted targets + N random others).

python scripts/eval_confidence.py A_late late [--others 1000] [--device cpu]  -> runs/<name>/confidence.jsonl
"""
import argparse
import json
import random
import time

import torch
from torch.utils.data import DataLoader

from smoldam.data.dataset import ObjectCaptions, collate, load_rows
from smoldam.model import SmolDAM
from smoldam.paths import RUNS

ap = argparse.ArgumentParser()
ap.add_argument("name")
ap.add_argument("fusion")
ap.add_argument("--others", type=int, default=1000)
ap.add_argument("--device", default="cpu")
ap.add_argument("--bs", type=int, default=16)
a = ap.parse_args()

rows = load_rows(["COCOStuff", "LVIS", "OpenImages", "SAM", "Mapillary"], "val")
quoted, rest = [r for r in rows if '"' in r["short"]], [r for r in rows if '"' not in r["short"]]
rows = quoted + random.Random(0).sample(rest, a.others)
print(f"val quoted {len(quoted)}, others {a.others}", flush=True)
model = SmolDAM(fusion=a.fusion, dtype=torch.float32 if a.device == "cpu" else torch.float16)
sd = torch.load(f"{RUNS}/{a.name}/weights_final.pt", map_location="cpu")
res = model.load_state_dict(sd, strict=False)
assert not res.unexpected_keys, res.unexpected_keys
model = model.to(a.device).eval()


@torch.no_grad()
def generate(px, mk, n=32):
    emb, att, _ = model.build(model.encode(px, mk), None)
    out = model.lm(inputs_embeds=emb, attention_mask=att, use_cache=True)
    B, ids, ps = len(emb), [], []
    done = torch.zeros(B, dtype=torch.bool, device=emb.device)
    for _ in range(n):
        p, t = model.lm_head(out.last_hidden_state[:, -1]).float().softmax(-1).max(-1)
        ids.append(t), ps.append(p)
        done |= t == model.eos_id
        if done.all():
            break
        att = torch.cat([att, att.new_ones(B, 1)], 1)
        out = model.lm(inputs_embeds=model._embed(t[:, None]), attention_mask=att,
                       past_key_values=out.past_key_values, use_cache=True)
    return torch.stack(ids, 1).tolist(), torch.stack(ps, 1).tolist()


t0, n = time.time(), 0
dl = DataLoader(ObjectCaptions(rows, False), a.bs, num_workers=3, collate_fn=collate)
with open(f"{RUNS}/{a.name}/confidence.jsonl", "w") as f:
    for px, mk, tgt, oid in dl:
        for s, p, t, i in zip(*generate(px.to(a.device), mk.to(a.device)), tgt, oid):
            k = s.index(model.eos_id) if model.eos_id in s else len(s)
            f.write(json.dumps({"id": i, "target": t, "pred": model.tok.decode(s[:k]).strip(),
                                "tokens": [model.tok.decode([x]) for x in s[:k]],
                                "probs": [round(x, 4) for x in p[:k]]}) + "\n")
            n += 1
        f.flush()
        if n % (a.bs * 5) == 0:
            print(f"{n}/{len(rows)} {time.time() - t0:.0f}s", flush=True)
print("finished", n, flush=True)
