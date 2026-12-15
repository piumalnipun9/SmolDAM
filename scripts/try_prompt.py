"""Try the current rewriting prompt on a fixed sample, next to the existing targets (nothing in data/ is changed).

python scripts/try_prompt.py [--show 20] [--n 500]  -> runs/rewriter_compare/try_prompt.jsonl
"""
import argparse
import json
import random
from collections import Counter

from vllm import LLM, SamplingParams

from smoldam.data.rewrite import TEXT_PART, check, clean, messages
from smoldam.paths import DATA, RUNS

ap = argparse.ArgumentParser()
ap.add_argument("--show", type=int, default=20)
ap.add_argument("--n", type=int, default=500)
a = ap.parse_args()
rng, rows = random.Random(1), []
for sub in ["COCOStuff", "LVIS", "OpenImages", "SAM", "Mapillary"]:
    old = {r["id"]: r for r in map(json.loads, open(f"{DATA}/ann/short_{sub}.jsonl"))}
    for r in map(json.loads, open(f"{DATA}/ann/dam_{sub}.jsonl")):
        if r["id"] in old and old[r["id"]]["reject"] is None:
            rows.append({"id": r["id"], "category": r["category"], "long": r["caption_long"], "old": old[r["id"]]["short"]})
rng.shuffle(rows)
# shown: 4 everyday objects, 6 with quoted text, the rest random; then more random ones for the statistics
pick = [next(r for r in rows if w in r["old"].split()) for w in ("wallet", "mug", "shoes", "floor")]
pick += [r for r in rows if '"' in r["old"]][:6]
ids = {r["id"] for r in pick}
pick += [r for r in rows if r["id"] not in ids][:a.n - len(pick)]

llm = LLM("Qwen/Qwen3-8B-AWQ", dtype="half", max_model_len=4096, gpu_memory_utilization=0.8, enable_prefix_caching=True)
outs = llm.chat([messages(r["category"], " ".join(r["long"].split()[:300])) for r in pick],
                SamplingParams(temperature=0, max_tokens=32), use_tqdm=False,
                chat_template_kwargs={"enable_thinking": False})
for r, o in zip(pick, outs):
    r["new"] = clean(o.outputs[0].text)
    r["reject"] = check(r["new"], r["category"], r["long"])
with open(f"{RUNS}/rewriter_compare/try_prompt.jsonl", "w") as f:
    f.writelines(json.dumps(r) + "\n" for r in pick)
for i, r in enumerate(pick[:a.show]):
    print(f"#{i + 1} [{r['category']}] {r['old']}  =>  {r['new']}  {r['reject'] or ''}\n     {r['long'][:330]}")
print("words (without text part)", sorted(Counter(len(TEXT_PART.sub("", r["new"]).split()) for r in pick).items()))
print("rejected", Counter(r["reject"] for r in pick if r["reject"]), "of", len(pick))
print([(r["new"], r["reject"]) for r in pick if r["reject"]][:15])
