"""Can a trained model read the quoted text in the targets? One teacher-forced pass per object.

For every quoted piece: `read` = the model's top choice is the target's token at every position of the piece (so greedy
decoding after the same opening words would produce exactly this text), `p` = its lowest token probability.
Text that the model cannot read should not be a training target: it teaches guessing.

python scripts/check_text.py E_xattn [--suffix _v2]  -> runs/<run>/text_check<suffix>.jsonl
"""
import argparse
import json
import re
import time

import torch
from torch.utils.data import DataLoader

from smoldam.data.dataset import ObjectCaptions, collate, load_rows
from smoldam.model import SmolDAM
from smoldam.paths import RUNS

ap = argparse.ArgumentParser()
ap.add_argument("run")
ap.add_argument("--suffix", default="_v2")
ap.add_argument("--bs", type=int, default=32)
ap.add_argument("--limit", type=int, default=0)
a = ap.parse_args()

cfg = json.load(open(f"{RUNS}/{a.run}/args.json"))
rows, split = [], {}
for sp in ("train", "val"):
    part = load_rows(cfg["subsets"], sp, suffix=a.suffix)
    part = [r for r in (part[i] for i in range(len(part))) if '"' in r["short"]]
    split.update({r["id"]: sp for r in part})
    rows += part[:a.limit] if a.limit else part
print(f"{len(rows)} captions with quoted text", flush=True)
model = SmolDAM(cfg["base"], cfg["fusion"], cfg["lora_r"], context=cfg.get("context", "concat"))
sd = torch.load(f"{RUNS}/{a.run}/weights_final.pt", map_location="cpu")
res = model.load_state_dict(sd, strict=False)
assert not res.unexpected_keys and {n for n, p in model.named_parameters() if p.requires_grad} <= set(sd)
model = model.cuda().eval()
dl = DataLoader(ObjectCaptions(rows, False, not cfg.get("no_full_view", False)), a.bs, num_workers=10, collate_fn=collate)

t0, n = time.time(), 0
with open(f"{RUNS}/{a.run}/text_check{a.suffix}.jsonl", "w") as f, torch.no_grad():
    for px, mk, tgt, ids in dl:
        with torch.autocast("cuda", dtype=torch.float16):
            emb, att, labels = model.build(model.encode(px.cuda(), mk.cuda()), tgt)
            h = model.lm(inputs_embeds=emb, attention_mask=att).last_hidden_state
        start = int((labels[0] != -100).nonzero()[0])                   # targets start at the same place in every row
        prob = model.lm_head(h[:, start - 1:-1].to(model.lm_head.weight.dtype)).float().softmax(-1)
        top = prob.argmax(-1)
        for b, (t, i) in enumerate(zip(tgt, ids)):
            enc = model.tok(" " + t, add_special_tokens=False, return_offsets_mapping=True)
            tok = enc.input_ids
            assert labels[b, start:start + len(tok)].tolist() == tok
            pieces = []
            for m in re.finditer(r'"([^"]+)"', " " + t):
                # tokens after the opening quote up to and including the closing one
                js = [j for j, (s, e) in enumerate(enc.offset_mapping) if e > m.start() + 1 and s < m.end()]
                p = [prob[b, j, tok[j]].item() for j in js]
                pieces.append({"text": m.group(1), "read": all(top[b, j].item() == tok[j] for j in js),
                               "p": round(min(p), 4), "top": model.tok.decode(top[b, js])})
            f.write(json.dumps({"id": i, "split": split[i], "short": t, "pieces": pieces}) + "\n")
        n += len(ids)
        if n % (a.bs * 50) == 0:
            f.flush()
            print(f"{n}/{len(rows)} {n / (time.time() - t0):.1f} obj/s", flush=True)
print("finished", n, flush=True)
