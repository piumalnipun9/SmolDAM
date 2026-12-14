"""Rewrite DAM long captions into short SmolDAM targets (style B) with a local LLM served by vLLM.

Reads  $SMOLDAM_DATA/data/ann/dam_<subset>.jsonl
Writes $SMOLDAM_DATA/data/ann/short_<subset>.jsonl  {"id", "short", "reject"}  (reject = None if the target passed)

Usage: python scripts/rewrite_captions.py COCOStuff [--limit 200] [--model Qwen/Qwen3-8B-AWQ]
"""
import argparse
import json
import os
import time

from vllm import LLM, SamplingParams

from smoldam.data.rewrite import check, clean, messages
from smoldam.paths import DATA

ap = argparse.ArgumentParser()
ap.add_argument("subsets", nargs="+")
ap.add_argument("--model", default="Qwen/Qwen3-8B-AWQ")
ap.add_argument("--limit", type=int, default=0, help="only the first N objects (for a quality check)")
ap.add_argument("--chunk", type=int, default=4096)
ap.add_argument("--suffix", default="")
a = ap.parse_args()

llm = LLM(a.model, dtype="half", max_model_len=4096, gpu_memory_utilization=float(os.environ.get("SMOLDAM_VLLM_MEM", "0.85")), enable_prefix_caching=True)
greedy = SamplingParams(temperature=0, max_tokens=32)
retry = SamplingParams(temperature=0.7, top_p=0.9, max_tokens=32, seed=0)
kw = {"chat_template_kwargs": {"enable_thinking": False}} if "Qwen3" in a.model else {}  # no <think> block

MAX_WORDS = 300  # a few captions are very long (one SAM caption overflowed a 2048-token context); the opening carries the object


def cap(r):
    return " ".join(r["caption_long"].split()[:MAX_WORDS])


for subset in a.subsets:
    rows = [json.loads(l) for l in open(f"{DATA}/ann/dam_{subset}.jsonl")]
    if a.limit:
        rows = rows[:a.limit]
    out_path = f"{DATA}/ann/short_{subset}{a.suffix}.jsonl"
    done = set()
    if os.path.exists(out_path):
        done = {json.loads(l)["id"] for l in open(out_path)}
    rows = [r for r in rows if r["id"] not in done]
    print(f"{subset}: {len(rows)} to rewrite ({len(done)} done)", flush=True)
    t, n_rej = time.time(), 0
    with open(out_path, "a") as f:
        for i in range(0, len(rows), a.chunk):
            part = rows[i:i + a.chunk]
            outs = [clean(o.outputs[0].text) for o in llm.chat([messages(r["category"], cap(r)) for r in part], greedy, use_tqdm=False, **kw)]
            rej = [check(o, r["category"], r["caption_long"]) for o, r in zip(outs, part)]
            bad = [j for j, x in enumerate(rej) if x]
            if bad:  # one sampled retry for rejected outputs
                again = llm.chat([messages(part[j]["category"], cap(part[j])) for j in bad], retry, use_tqdm=False, **kw)
                for j, o in zip(bad, again):
                    o = clean(o.outputs[0].text)
                    r2 = check(o, part[j]["category"], part[j]["caption_long"])
                    if r2 is None:
                        outs[j], rej[j] = o, None
            for r, o, x in zip(part, outs, rej):
                f.write(json.dumps({"id": r["id"], "short": o, "reject": x}) + "\n")
                n_rej += x is not None
            f.flush()
            k = i + len(part)
            print(f"  {k}/{len(rows)}  {k / (time.time() - t):.1f} obj/s  rejected {n_rej}", flush=True)
