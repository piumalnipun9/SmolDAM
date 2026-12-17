"""Compare trained runs on the same val objects: every object whose target once had quoted text + N random others.

Text counts as supported if it appears in DAM's long description (ignoring case); anything else is invented or misread.
Name = last word of the phrase before any "with ..." / quoted part, compared with the target's.
python scripts/eval_captions.py E_xattn F_xattn_v3 H_dam_v3 [--others 1500]  -> runs/compare/<run>.jsonl + summary
"""
import argparse
import json
import math
import os
import random
import re
from collections import Counter

import torch
from torch.utils.data import DataLoader

from smoldam.data.dataset import ObjectCaptions, collate, load_rows
from smoldam.model import SmolDAM
from smoldam.paths import DATA, RUNS

ap = argparse.ArgumentParser()
ap.add_argument("runs", nargs="+")
ap.add_argument("--others", type=int, default=1500)
ap.add_argument("--bs", type=int, default=32)
a = ap.parse_args()
SUBS = ["COCOStuff", "LVIS", "OpenImages", "SAM", "Mapillary"]
Q = re.compile(r'"([^"]+)"')
os.makedirs(f"{RUNS}/compare", exist_ok=True)
had = {r["id"] for r in load_rows(SUBS, "val", suffix="_v2") if '"' in r["short"]}
rows = load_rows(SUBS, "val", suffix="_v3")
text = [r for r in rows if r["id"] in had]
rest = random.Random(0).sample([r for r in rows if r["id"] not in had], a.others)
rows = text + rest
ids = {r["id"] for r in rows}
long = {r["id"]: r["caption_long"] for s in SUBS for r in map(json.loads, open(f"{DATA}/ann/dam_{s}.jsonl")) if r["id"] in ids}


@torch.no_grad()
def generate(m, px, mk, n=32):
    emb, att, _ = m.build(m.encode(px, mk), None)
    out, T, P = m.lm(inputs_embeds=emb, attention_mask=att, use_cache=True), [], []
    done = torch.zeros(len(emb), dtype=torch.bool, device=emb.device)
    for _ in range(n):
        p, t = m.lm_head(out.last_hidden_state[:, -1]).float().softmax(-1).max(-1)
        T.append(t), P.append(p)
        done |= t == m.eos_id
        if done.all():
            break
        att = torch.cat([att, att.new_ones(len(emb), 1)], 1)
        out = m.lm(inputs_embeds=m._embed(t[:, None]), attention_mask=att, past_key_values=out.past_key_values, use_cache=True)
    return torch.stack(T, 1).tolist(), torch.stack(P, 1).tolist()


def words(s):
    return re.findall(r"[^\W_]+", s.lower())


def name(s):
    w = words(re.split(r'\s(?:with|reading|labell?ed|numbered|in|on|of)\b|"', s)[0])
    w = w[-1] if w else ""
    return w[:-1] if w.endswith("s") and not w.endswith("ss") else w


def f1(p, t):
    p, t = words(p), words(t)
    return 2 * sum((Counter(p) & Counter(t)).values()) / max(len(p) + len(t), 1)


def supported(q, i):
    return f" {' '.join(words(q))} " in f" {' '.join(words(long[i]))} "


score = {}
for run in a.runs:
    m, cfg = SmolDAM.from_run(f"{RUNS}/{run}")
    m = m.cuda().eval()
    recs = []
    for px, mk, tgt, oid in DataLoader(ObjectCaptions(rows, False, not cfg.get("no_full_view", False)), a.bs,
                                       num_workers=10, collate_fn=collate):
        with torch.autocast("cuda", dtype=torch.float16):
            T, P = generate(m, px.cuda(), mk.cuda())
        for s, p, t, i in zip(T, P, tgt, oid):
            k = s.index(m.eos_id) if m.eos_id in s else len(s)
            pred = m.tok.decode(s[:k]).strip()
            recs.append({"id": i, "target": t, "pred": pred, "had_text": i in had,
                         "conf": round(math.exp(sum(math.log(max(x, 1e-9)) for x in p[:k]) / max(k, 1)), 4),
                         "tokens": [[m.tok.decode([x]), round(y, 4)] for x, y in zip(s[:k], p[:k])],
                         "text_ok": [supported(q, i) for q in Q.findall(pred)]})
    with open(f"{RUNS}/compare/{run}.jsonl", "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in recs)
    del m
    torch.cuda.empty_cache()
    o = [r for r in recs if not r["had_text"]]
    n = len(o)
    same = [name(r["pred"]) == name(r["target"]) for r in o]
    score[run] = {"name": same, "f1": [f1(r["pred"], r["target"]) for r in o]}
    order = sorted(range(n), key=lambda j: o[j]["conf"])
    fifths = [order[k * n // 5:(k + 1) * n // 5] for k in range(5)]
    q = [x for r in recs for x in r["text_ok"]]
    print(f"{run}: n={n} name {sum(same) / n:.3f} F1 {sum(score[run]['f1']) / n:.3f} "
          f"zero overlap {sum(x == 0 for x in score[run]['f1']) / n:.3f} "
          f"exact {sum(r['pred'].lower() == r['target'].lower() for r in o) / n:.3f} "
          f"words {sum(len(r['pred'].split()) for r in o) / n:.2f} "
          f"name by confidence fifth {[round(sum(same[j] for j in x) / len(x), 2) for x in fifths]}\n"
          f"   text: {len(recs) - n} objects that had text + {n} others; captions with quotes "
          f"{sum(bool(r['text_ok']) for r in recs)} ({sum(bool(r['text_ok']) for r in o)} on others); "
          f"pieces {len(q)}, supported {sum(q)}, invented/misread {len(q) - sum(q)}", flush=True)
rng = random.Random(0)
for k, x in enumerate(a.runs):
    for y in a.runs[k + 1:]:
        for key in ("name", "f1"):
            d = [p - r for p, r in zip(score[y][key], score[x][key])]
            b = sorted(sum(rng.choices(d, k=len(d))) / len(d) for _ in range(2000))
            print(f"{y} - {x} {key}: {sum(d) / len(d):+.3f} [{b[50]:+.3f}, {b[1949]:+.3f}]")
