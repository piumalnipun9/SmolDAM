"""Compare rewriting LLMs on the same sample of DAM objects.

Sample: 50 objects from COCOStuff / LVIS / OpenImages raw annotations; 15 of them have quoted text in the long
caption (to test text copying). Each model rewrites all 50 with the same prompt and checks (greedy, no retry).
Writes $SMOLDAM_DATA/runs/rewriter_compare/<model>.jsonl and a side-by-side markdown table.

Usage: python scripts/compare_rewriters.py Qwen/Qwen2.5-7B-Instruct-AWQ Qwen/Qwen3-8B-AWQ
"""
import gc
import json
import os
import random
import re
import sys
import time

import torch
from vllm import LLM, SamplingParams

from smoldam.data.rewrite import check, clean, messages
from smoldam.paths import RAW, RUNS

OUT = f"{RUNS}/rewriter_compare"
os.makedirs(OUT, exist_ok=True)
QUOTE = re.compile(r'"[^"]{2,}"|\'[A-Z0-9][^\']{1,}\'')

sample_path = f"{OUT}/sample.json"
if os.path.exists(sample_path):
    sample = json.load(open(sample_path))
else:
    rng = random.Random(0)
    pool = []
    for sub in ["COCOStuff", "LVIS", "OpenImages"]:
        d = json.load(open(f"{RAW}/dam/{sub}/annotations.json"))
        pool += [{"id": f"{sub}/{a['ann_id']}", "category": a["category"], "caption": a["caption"]}
                 for v in d.values() for a in v]
    text = [p for p in pool if QUOTE.search(p["caption"])]
    plain = [p for p in pool if not QUOTE.search(p["caption"])]
    sample = rng.sample(text, 15) + rng.sample(plain, 35)
    rng.shuffle(sample)
    json.dump(sample, open(sample_path, "w"), indent=1)
# SMOLDAM_PICK="4,10,34" runs only those rows (1-based) of the sample; SMOLDAM_TAG names the outputs
if os.environ.get("SMOLDAM_PICK"):
    sample = [sample[int(i) - 1] for i in os.environ["SMOLDAM_PICK"].split(",")]
TAG = os.environ.get("SMOLDAM_TAG", "")

results = {}
for model in sys.argv[1:]:
    llm = LLM(model, dtype="half", max_model_len=2048,
              gpu_memory_utilization=float(os.environ.get("SMOLDAM_VLLM_MEM", "0.6")))
    kw = {"chat_template_kwargs": {"enable_thinking": False}} if "Qwen3" in model else {}
    t = time.time()
    outs = llm.chat([messages(s["category"], s["caption"]) for s in sample], SamplingParams(temperature=0, max_tokens=32),
                    use_tqdm=False, **kw)
    dt = time.time() - t
    rows = []
    for s, o in zip(sample, outs):
        short = clean(o.outputs[0].text)
        rows.append({"id": s["id"], "short": short, "reject": check(short, s["category"], s["caption"])})
    results[model] = rows
    tag = model.split("/")[-1] + TAG
    with open(f"{OUT}/{tag}.jsonl", "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    nw = sorted(len(r["short"].split()) for r in rows)
    print(f"{tag}: {len(rows)} in {dt:.1f}s, rejected {sum(r['reject'] is not None for r in rows)}, "
          f"words mean {sum(nw) / len(nw):.1f} median {nw[len(nw) // 2]}", flush=True)
    del llm
    gc.collect()
    torch.cuda.empty_cache()

names = [m.split("/")[-1] for m in results]
with open(f"{OUT}/compare{TAG}.md", "w") as f:
    f.write("| # | category | long caption | " + " | ".join(names) + " |\n|" + "---|" * (3 + len(names)) + "\n")
    for i, s in enumerate(sample):
        cells = []
        for m in results:
            r = results[m][i]
            cells.append(r["short"].replace("|", "/") + (f" **[{r['reject']}]**" if r["reject"] else ""))
        f.write(f"| {i + 1} | {s['category']} | {s['caption'].replace('|', '/')} | " + " | ".join(cells) + " |\n")
print(f"wrote {OUT}/compare{TAG}.md")
