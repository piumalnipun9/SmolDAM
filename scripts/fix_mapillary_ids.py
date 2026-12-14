"""One-off repair: Mapillary ann_ids are per image, so make ids unique as Mapillary/<image stem>_<ann_id>.

short_Mapillary.jsonl was written in the same order as dam_Mapillary.jsonl (one run, nothing skipped), so rows
are matched by position; the old ids must agree row by row and the stored reject reasons must re-check the same.
"""
import json
import os

from smoldam.data.rewrite import check
from smoldam.paths import DATA

dam_p, short_p = f"{DATA}/ann/dam_Mapillary.jsonl", f"{DATA}/ann/short_Mapillary.jsonl"
dam = [json.loads(l) for l in open(dam_p)]
short = [json.loads(l) for l in open(short_p)]
assert len(dam) == len(short), (len(dam), len(short))
same_reject = 0
for d, s in zip(dam, short):
    assert d["id"] == s["id"], (d["id"], s["id"])
    same_reject += check(s["short"], d["category"], d["caption_long"]) == s["reject"]
print(f"rows {len(dam)}, old ids agree row by row, reject reason re-checks the same on {same_reject}")
for d, s in zip(dam, short):
    stem = os.path.splitext(os.path.basename(d["image"]))[0]
    d["id"] = s["id"] = f"Mapillary/{stem}_{d['id'].split('/', 1)[1]}"
ids = [d["id"] for d in dam]
assert len(set(ids)) == len(ids), "still not unique"
for p, rows in [(dam_p, dam), (short_p, short)]:
    os.replace(p, p + ".bak")
    with open(p, "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
print(f"unique ids now: {len(set(ids))}; example {ids[0]}; old files kept as .bak")
