"""Train SmolDAM on short object captions.

python scripts/train.py --name late_r32 --fusion late [--subsets COCOStuff LVIS OpenImages SAM Mapillary] [--steps 20000] [--resume]

Several GPUs: torchrun --standalone --nproc_per_node 2 scripts/train.py ... (--bs is the total batch, split evenly).

Saves only the trained weights (mask fusion, connector, view embedding, LoRA) to $SMOLDAM_DATA/runs/<name>/.
Every --eval-every steps: val loss and greedy captions on --eval-n val objects (written to preds_<step>.jsonl).
"""
import argparse
import json
import math
import os
import random
import time
from datetime import timedelta

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler

from smoldam.data.dataset import ObjectCaptions, collate, load_rows
from smoldam.model import SmolDAM
from smoldam.paths import RUNS

ap = argparse.ArgumentParser()
ap.add_argument("--name", required=True)
ap.add_argument("--fusion", default="late", choices=["late", "early", "none"])
ap.add_argument("--subsets", nargs="+", default=["COCOStuff", "LVIS", "OpenImages", "SAM", "Mapillary"])
ap.add_argument("--base", default="HuggingFaceTB/SmolVLM-256M-Instruct")
ap.add_argument("--lora-r", type=int, default=32)
ap.add_argument("--context", default="concat", choices=["concat", "xattn", "dam"], help="how the full frame is used")
ap.add_argument("--train-encoder", action="store_true", help="fine-tune the vision encoder (early fusion only)")
ap.add_argument("--lr-enc", type=float, default=1e-5, help="for the vision encoder")
ap.add_argument("--no-full-view", action="store_true", help="focal crop only")
ap.add_argument("--bs", type=int, default=32, help="total batch over all GPUs")
ap.add_argument("--steps", type=int, default=20000)
ap.add_argument("--lr", type=float, default=2e-4)
ap.add_argument("--lr-new", type=float, default=5e-4, help="for mask fusion / view embedding (zero-init)")
ap.add_argument("--warmup", type=int, default=500)
ap.add_argument("--eval-every", type=int, default=2000)
ap.add_argument("--eval-n", type=int, default=500)
ap.add_argument("--workers", type=int, default=8, help="data workers per GPU")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--resume", action="store_true", help="continue from <run>/last.pt if it exists")
ap.add_argument("--init-from", help="run folder whose weights_final.pt start this run (fine-tune instead of starting new)")
ap.add_argument("--hints", type=float, nargs=2, metavar=("P_TRUE", "P_WRONG"),
                help="put a detector label in the prompt: the true one with P_TRUE, a wrong one with P_WRONG, none otherwise")
ap.add_argument("--short-suffix", default="", help="read short_<subset><suffix>.jsonl targets")
a = ap.parse_args()

world, rank = int(os.environ.get("WORLD_SIZE", 1)), int(os.environ.get("RANK", 0))
if world > 1:
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl", timeout=timedelta(hours=1))   # the other ranks wait while rank 0 evaluates
assert a.bs % world == 0, "--bs must divide evenly over the GPUs"
main = rank == 0
torch.manual_seed(a.seed + rank)
random.seed(a.seed + rank)
out = f"{RUNS}/{a.name}"
os.makedirs(out, exist_ok=True)
if main:
    json.dump({**vars(a), "gpus": world}, open(f"{out}/args.json", "w"), indent=1)

train_rows = load_rows(a.subsets, "train", suffix=a.short_suffix)
val_rows = load_rows(a.subsets, "val", suffix=a.short_suffix)
random.Random(0).shuffle(val_rows)
val_rows = val_rows[:max(a.eval_n, 2000)]
if main:
    print(f"train {len(train_rows)}  val {len(val_rows)}  gpus {world}", flush=True)
full = not a.no_full_view
hints = tuple(a.hints) if a.hints else None
train_ds = ObjectCaptions(train_rows, True, full, hints)
sampler = DistributedSampler(train_ds, shuffle=True, seed=a.seed, drop_last=True) if world > 1 else None
dl = DataLoader(train_ds, a.bs // world, shuffle=sampler is None, sampler=sampler, num_workers=a.workers, collate_fn=collate,
                drop_last=True, persistent_workers=True, pin_memory=True)
vdl = DataLoader(ObjectCaptions(val_rows, False, full, hints), a.bs, num_workers=4, collate_fn=collate)

model = SmolDAM(a.base, a.fusion, a.lora_r, context=a.context, train_encoder=a.train_encoder).cuda()
NEW = ("mask", "view_emb", "xattn")   # modules that start from scratch: higher learning rate
new = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith(NEW)]
rest = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith(NEW + ("vision.",))]
enc = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith("vision.")]
if main:
    print(f"trainable: new {sum(p.numel() for p in new) / 1e6:.2f}M, connector+LoRA {sum(p.numel() for p in rest) / 1e6:.2f}M, "
          f"encoder {sum(p.numel() for p in enc) / 1e6:.2f}M")
opt = torch.optim.AdamW([{"params": new, "lr": a.lr_new}, {"params": rest, "lr": a.lr}]
                        + ([{"params": enc, "lr": a.lr_enc}] if enc else []), weight_decay=0.01)
base_lrs = [g["lr"] for g in opt.param_groups]
scaler = torch.amp.GradScaler()
# DDP copies rank 0's weights to every GPU and averages gradients; saving and evaluation use the plain `model`
net = DistributedDataParallel(model, device_ids=[torch.cuda.current_device()]) if world > 1 else model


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
    for px, mk, tgt, ids, *hs in vdl:
        px, mk = px.cuda(non_blocking=True), mk.cuda(non_blocking=True)
        hs = hs[0] if hs else [None] * len(ids)
        with torch.autocast("cuda", dtype=torch.float16):
            losses.append(model(px, mk, tgt, hs).item())
            if len(preds) < a.eval_n:
                for i, p, t, h in zip(ids, model.generate(px, mk, hints=hs), tgt, hs):
                    preds.append({"id": i, "pred": p, "target": t, "hint": h})
    with open(f"{out}/preds_{step}.jsonl", "w") as f:
        f.writelines(json.dumps(p) + "\n" for p in preds)
    exact = sum(p["pred"].lower() == p["target"].lower() for p in preds) / len(preds)
    model.train()
    return sum(losses) / len(losses), exact


if a.init_from:
    res = model.load_state_dict(torch.load(f"{a.init_from}/weights_final.pt", map_location="cpu"), strict=False)
    assert not res.unexpected_keys, res.unexpected_keys
    if main:
        print(f"initialised from {a.init_from}", flush=True)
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
net.train()
model.vision.eval()
epoch = 0
while step < a.steps:
    if sampler is not None:
        sampler.set_epoch(epoch)
    epoch += 1
    for px, mk, tgt, _, *hs in dl:
        px, mk = px.cuda(non_blocking=True), mk.cuda(non_blocking=True)
        with torch.autocast("cuda", dtype=torch.float16):
            loss = net(px, mk, tgt, hs[0] if hs else None)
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
        if step % 50 == 0 and not main:
            run_loss = 0.0
        if step % 50 == 0 and main:   # loss of rank 0's share of the batch
            rec = {"step": step, "loss": run_loss / 50, "lr": opt.param_groups[1]["lr"], "s_per_step": (time.time() - t0) / 50}
            print(json.dumps(rec), flush=True)
            log.write(json.dumps(rec) + "\n"); log.flush()
            run_loss, t0 = 0.0, time.time()
        at_eval = step % a.eval_every == 0 or step == a.steps
        if at_eval and main:
            vl, ex = evaluate(step)
            rec = {"step": step, "val_loss": vl, "val_exact": ex}
            print(json.dumps(rec), flush=True)
            log.write(json.dumps(rec) + "\n"); log.flush()
            save(step)
            save_last(step)
        if at_eval:
            if world > 1:
                dist.barrier()
            t0 = time.time()
        if step >= a.steps:
            break
if main:
    save("final")
if world > 1:
    dist.destroy_process_group()
