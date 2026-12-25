"""Compare trained runs on the same val objects: every object whose target once had quoted text + N random others.

Text counts as supported if it appears in DAM's long description (ignoring case); anything else is invented or misread.
Name = last word of the phrase before any "with ..." / quoted part, compared with the target's.
A run trained with detector labels can be given one: <run>:true (the object's dataset category), <run>:wrong (another
object's category, the same one for every run), <run>:yoloe (runs/compare/labels_yoloe*.json, scripts/label_yoloe.py).
python scripts/eval_captions.py H_dam_v3 I_hint_h I_hint_h:true I_hint_h:wrong [--others 1500]
  -> runs/compare/<run>[_<hint>].jsonl + summary
"""
import argparse
import glob
import json
import math
import os
import random
import re
from collections import Counter

import torch
from torch.utils.data import DataLoader

from smoldam.data.dataset import ObjectCaptions, collate, clean_label, load_rows
from smoldam.model import SmolDAM
from smoldam.paths import DATA, RUNS

ap = argparse.ArgumentParser()
ap.add_argument("runs", nargs="+")
ap.add_argument("--others", type=int, default=1500)
ap.add_argument("--bs", type=int, default=32)
ap.add_argument("--workers", type=int, default=10)
ap.add_argument("--reuse", action="store_true", help="use runs/compare/<run>.jsonl where it exists (runs done in parallel)")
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
def generate(m, px, mk, hints=None, n=32):
    emb, att, _ = m.build(m.encode(px, mk), None, hints)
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


def predict(folder, mode, given):
    """Captions of all objects by one run; given: {id: detector label}."""
    m, cfg = SmolDAM.from_run(f"{RUNS}/{folder}")
    if mode and not cfg.get("hints"):
        raise SystemExit(f"{folder} was not trained with detector labels")
    m = m.cuda().eval()
    recs = []
    for px, mk, tgt, oid in DataLoader(ObjectCaptions(rows, False, not cfg.get("no_full_view", False)), a.bs,
                                       num_workers=a.workers, collate_fn=collate):
        with torch.autocast("cuda", dtype=torch.float16):
            T, P = generate(m, px.cuda(), mk.cuda(), [given.get(i) for i in oid])
        for s, p, t, i in zip(T, P, tgt, oid):
            k = s.index(m.eos_id) if m.eos_id in s else len(s)
            pred = m.tok.decode(s[:k]).strip()
            recs.append({"id": i, "target": t, "pred": pred, "hint": given.get(i), "had_text": i in had,
                         "conf": round(math.exp(sum(math.log(max(x, 1e-9)) for x in p[:k]) / max(k, 1)), 4),
                         "tokens": [[m.tok.decode([x]), round(y, 4)] for x, y in zip(s[:k], p[:k])],
                         "text_ok": [supported(q, i) for q in Q.findall(pred)]})
    return recs


score = {}
label = {r["id"]: clean_label(r["category"]) for r in rows}
pick = random.Random(1)
wrong = {i: pick.choice([x for x in pick.choices(list(label.values()), k=50) if x and x != label[i]]) for i in label}
for run in a.runs:
    folder, _, mode = run.partition(":")
    given = {"": {}, "true": label, "wrong": wrong}[mode] if mode != "yoloe" else \
        {i: x for f in glob.glob(f"{RUNS}/compare/labels_yoloe*.json") for i, x in json.load(open(f)).items()}
    file = f"{RUNS}/compare/{run.replace(':', '_')}.jsonl"
    if a.reuse and os.path.exists(file):
        recs = [json.loads(x) for x in open(file)]
        assert {r["id"] for r in recs} == ids, f"{file}: other objects"
    else:
        recs = predict(folder, mode, given)
        with open(file, "w") as f:
            f.writelines(json.dumps(r) + "\n" for r in recs)
    o = [r for r in recs if not r["had_text"]]
    n = len(o)
    same = [name(r["pred"]) == name(r["target"]) for r in o]
    score[run] = {"name": same, "f1": [f1(r["pred"], r["target"]) for r in o]}
    order = sorted(range(n), key=lambda j: o[j]["conf"])
    fifths = [order[k * n // 5:(k + 1) * n // 5] for k in range(5)]
    q = [x for r in recs for x in r["text_ok"]]
    if mode:
        h = [r for r in o if r.get("hint")]
        print(f"{run}: {len(h)} of {n} have a label; it is the target's name in "
              f"{sum(name(r['hint']) == name(r['target']) for r in h) / len(h):.3f}, the caption's in "
              f"{sum(name(r['hint']) == name(r['pred']) for r in h) / len(h):.3f}")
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
