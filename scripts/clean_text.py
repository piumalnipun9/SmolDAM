"""Remove quoted text that no trained model can read from the targets: 'green sign reading "Xyz"' -> 'green sign'.

A piece stays if at least one run in --runs read it (see check_text.py) with lowest token probability >= --min-p.
Reads short_<subset><src>.jsonl, writes short_<subset><dst>.jsonl; the source files stay unchanged.

python scripts/clean_text.py --runs E_xattn C_early [--src _v2] [--dst _v3] [--min-p 0.5]
"""
import argparse
import json
import random
import re
from collections import Counter

from smoldam.data.rewrite import MAX_WORDS, MENTIONS_TEXT, MIN_WORDS, TEXT_PART
from smoldam.paths import DATA, RUNS

ap = argparse.ArgumentParser()
ap.add_argument("--runs", nargs="+", required=True)
ap.add_argument("--src", default="_v2")
ap.add_argument("--dst", default="_v3")
ap.add_argument("--min-p", type=float, default=0.5)
a = ap.parse_args()
PIECE = re.compile(r'"([^"]+)"')
TAIL = re.compile(r"(\s+(reading|labell?ed|numbered|house number|number|titled|named|called|marked|saying|says|showing|displaying|featuring|branded|stamped|printed|inscribed|letters?|text|with|and|the|of|a))+$", re.I)


def strip_text(s, keep):
    """s without the quoted pieces whose flag in `keep` is False."""
    ms = list(PIECE.finditer(s))
    if all(keep):
        return s
    head, after = s[:ms[0].start()].rstrip(), s[ms[-1].end():].strip(" ,")
    base = TAIL.sub("", " " + head).strip()
    left = [f'"{m.group(1)}"' for m, k in zip(ms, keep) if k]
    if left and not after:                                      # ... reading "A" and "B" -> ... reading "A"
        return f"{head} " + " and ".join(left)
    if after and not re.search(r"\bwith$", head):                # white "P" parking sign -> white parking sign
        return f"{base} {after}"
    return base                                                 # the rest belongs to the text: van with "X" logo -> van


reads = [{r["id"]: r for r in map(json.loads, open(f"{RUNS}/{n}/text_check{a.src}.jsonl"))} for n in a.runs]
stat, shown = Counter(), []
for sub in ["COCOStuff", "LVIS", "OpenImages", "SAM", "Mapillary"]:
    with open(f"{DATA}/ann/short_{sub}{a.dst}.jsonl", "w") as f:
        for r in map(json.loads, open(f"{DATA}/ann/short_{sub}{a.src}.jsonl")):
            if r["reject"] is None and r["id"] in reads[0]:
                recs = [x[r["id"]] for x in reads]
                assert all(x["short"] == r["short"] for x in recs), r
                keep = [any(p["read"] and p["p"] >= a.min_p for p in ps) for ps in zip(*(x["pieces"] for x in recs))]
                new = strip_text(r["short"], keep)
                words = TEXT_PART.sub("", new).split()
                if new != r["short"]:
                    bad = not MIN_WORDS <= len(words) <= MAX_WORDS or MENTIONS_TEXT.search(TEXT_PART.sub("", new))
                    stat["dropped" if bad else "text removed" if '"' not in new else "text partly removed"] += 1
                    shown.append((r["short"], new, "DROPPED" if bad else ""))
                    r = {**r, "short": new, "reject": "unreadable text" if bad else None}
                else:
                    stat["kept"] += 1
            elif r["reject"] is None and '"' in r["short"]:
                stat["not checked (not used in training)"] += 1
            f.write(json.dumps(r) + "\n")
print(dict(stat))
for s in random.Random(0).sample(shown, 40):
    print("  ", s[0], " => ", s[1], s[2])
print([s[:2] for s in shown if s[2]][:25])
