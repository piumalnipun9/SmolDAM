"""Train SmolDAM on short object captions.

python scripts/train.py --name late_r32 --fusion late [--subsets COCOStuff LVIS OpenImages SAM Mapillary] [--steps 20000] [--resume]

Saves only the trained weights (mask fusion, connector, view embedding, LoRA) to $SMOLDAM_DATA/runs/<name>/.
Every --eval-every steps: val loss and greedy captions on --eval-n val objects (written to preds_<step>.jsonl).
"""
import argparse
import json
import math
import os
import random
import time

import torch
from torch.utils.data import DataLoader

from smoldam.data.dataset import ObjectCaptions, collate, load_rows
from smoldam.model import SmolDAM
from smoldam.paths import RUNS

ap = argparse.ArgumentParser()
ap.add_argument("--name", required=True)
ap.add_argument("--fusion", default="late", choices=["late", "early", "none"])
ap.add_argument("--subsets", nargs="+", default=["COCOStuff", "LVIS", "OpenImages", "SAM", "Mapillary"])
ap.add_argument("--base", default="HuggingFaceTB/SmolVLM-256M-Instruct")
ap.add_argument("--lora-r", type=int, default=32)
ap.add_argument("--no-full-view", action="store_true", help="focal crop only")
ap.add_argument("--bs", type=int, default=32)
ap.add_argument("--steps", type=int, default=20000)
ap.add_argument("--lr", type=float, default=2e-4)
ap.add_argument("--lr-new", type=float, default=5e-4, help="for mask fusion / view embedding (zero-init)")
ap.add_argument("--warmup", type=int, default=500)
ap.add_argument("--eval-every", type=int, default=2000)
ap.add_argument("--eval-n", type=int, default=500)
ap.add_argument("--workers", type=int, default=8)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--resume", action="store_true", help="continue from <run>/last.pt if it exists")
ap.add_argument("--short-suffix", default="", help="read short_<subset><suffix>.jsonl targets")
a = ap.parse_args()

torch.manual_seed(a.seed)
random.seed(a.seed)
out = f"{RUNS}/{a.name}"
os.makedirs(out, exist_ok=True)
json.dump(vars(a), open(f"{out}/args.json", "w"), indent=1)

train_rows = load_rows(a.subsets, "train", suffix=a.short_suffix)
val_rows = load_rows(a.subsets, "val", suffix=a.short_suffix)
random.Random(0).shuffle(val_rows)
val_rows = val_rows[:max(a.eval_n, 2000)]
print(f"train {len(train_rows)}  val {len(val_rows)}", flush=True)
full = not a.no_full_view
dl = DataLoader(ObjectCaptions(train_rows, True, full), a.bs, shuffle=True, num_workers=a.workers, collate_fn=collate,
                drop_last=True, persistent_workers=True, pin_memory=True)
vdl = DataLoader(ObjectCaptions(val_rows, False, full), a.bs, num_workers=4, collate_fn=collate)

model = SmolDAM(a.base, a.fusion, a.lora_r).cuda()
new = [p for n, p in model.named_parameters() if p.requires_grad and (n.startswith("mask") or n.startswith("view_emb"))]
rest = [p for n, p in model.named_parameters() if p.requires_grad and not (n.startswith("mask") or n.startswith("view_emb"))]
print(f"trainable: new {sum(p.numel() for p in new) / 1e6:.2f}M, connector+LoRA {sum(p.numel() for p in rest) / 1e6:.2f}M")
opt = torch.optim.AdamW([{"params": new, "lr": a.lr_new}, {"params": rest, "lr": a.lr}], weight_decay=0.01)
base_lrs = [g["lr"] for g in opt.param_groups]
scaler = torch.amp.GradScaler()


def lr_at(step):
    if step < a.warmup:
        return step / a.warmup
    return 0.5 * (1 + math.cos(math.pi * (step - a.warmup) / max(1, a.steps - a.warmup)))


def save(tag):
    sd = {n: p.detach().cpu() for n, p in model.named_parameters() if p.requires_grad}
    torch.save(sd, f"{out}/weights_{tag}.pt")


def save_last(step):  # everything needed to resume; overwritten at every eval
    sd = {n: p.detach().cpu() for n, p in model.named_parameters() if p.requires_grad}
    torch.save({"weights": sd, "opt": opt.state_dict(), "scaler": scaler.state_dict(), "step": step},
               f"{out}/last.pt.tmp")
    os.replace(f"{out}/last.pt.tmp", f"{out}/last.pt")


@torch.no_grad()
def evaluate(step):
    model.eval()
    losses, preds = [], []
    for px, mk, tgt, ids in vdl:
        px, mk = px.cuda(non_blocking=True), mk.cuda(non_blocking=True)
        with torch.autocast("cuda", dtype=torch.float16):
            losses.append(model(px, mk, tgt).item())
            if len(preds) < a.eval_n:
                for i, p, t in zip(ids, model.generate(px, mk), tgt):
                    preds.append({"id": i, "pred": p, "target": t})
    with open(f"{out}/preds_{step}.jsonl", "w") as f:
        f.writelines(json.dumps(p) + "\n" for p in preds)
    exact = sum(p["pred"].lower() == p["target"].lower() for p in preds) / len(preds)
    model.train()
    return sum(losses) / len(losses), exact


log = open(f"{out}/log.jsonl", "a")
step, t0, run_loss = 0, time.time(), 0.0
if a.resume and os.path.exists(f"{out}/last.pt"):
    ck = torch.load(f"{out}/last.pt", map_location="cpu")
    missing = model.load_state_dict(ck["weights"], strict=False)
    assert not missing.unexpected_keys, missing.unexpected_keys
    opt.load_state_dict(ck["opt"])
    scaler.load_state_dict(ck["scaler"])
    step = ck["step"]
    print(f"resumed from step {step}", flush=True)
model.train()
model.vision.eval()
while step < a.steps:
    for px, mk, tgt, _ in dl:
        px, mk = px.cuda(non_blocking=True), mk.cuda(non_blocking=True)
        with torch.autocast("cuda", dtype=torch.float16):
            loss = model(px, mk, tgt)
        scaler.scale(loss).backward()
        run_loss += loss.item()
        for g, b in zip(opt.param_groups, base_lrs):
            g["lr"] = b * lr_at(step)
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.trainable(), 1.0)
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)
        step += 1
        if step % 50 == 0:
            rec = {"step": step, "loss": run_loss / 50, "lr": opt.param_groups[1]["lr"], "s_per_step": (time.time() - t0) / 50}
            print(json.dumps(rec), flush=True)
            log.write(json.dumps(rec) + "\n"); log.flush()
            run_loss, t0 = 0.0, time.time()
        if step % a.eval_every == 0 or step == a.steps:
            vl, ex = evaluate(step)
            rec = {"step": step, "val_loss": vl, "val_exact": ex}
            print(json.dumps(rec), flush=True)
            log.write(json.dumps(rec) + "\n"); log.flush()
            save(step)
            save_last(step)
            t0 = time.time()
        if step >= a.steps:
            break
save("final")
