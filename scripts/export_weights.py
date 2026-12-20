"""Convert trained runs to safetensors for release: <out>/<run>/{args.json, model.safetensors}.

Only the trained parameters are stored (mask fusion, cross-attention, connector, view embedding, LoRA, and the vision encoder
for runs trained with --train-encoder); the SmolVLM-256M base weights are downloaded from the Hub when the model is built.
Every file is read back and compared with the original, tensor by tensor.

python scripts/export_weights.py --out $SMOLDAM_DATA/hf_models A_late B_none C_early D_crop E_xattn F_xattn_v3 H_dam_v3
"""
import argparse
import json
import os
import shutil

import torch
from safetensors.torch import load_file, save_file

from smoldam.paths import RUNS

ap = argparse.ArgumentParser()
ap.add_argument("runs", nargs="+")
ap.add_argument("--out", required=True)
a = ap.parse_args()
for run in a.runs:
    sd = torch.load(f"{RUNS}/{run}/weights_final.pt", map_location="cpu")
    sd = {k: v.detach().contiguous() for k, v in sd.items()}
    os.makedirs(f"{a.out}/{run}", exist_ok=True)
    shutil.copy(f"{RUNS}/{run}/args.json", f"{a.out}/{run}/args.json")
    save_file(sd, f"{a.out}/{run}/model.safetensors", metadata={"format": "pt", "run": run})
    back = load_file(f"{a.out}/{run}/model.safetensors")
    assert back.keys() == sd.keys() and all(torch.equal(back[k], sd[k]) and back[k].dtype == sd[k].dtype for k in sd), run
    n = sum(v.numel() for v in sd.values())
    print(f"{run}: {len(sd)} tensors, {n / 1e6:.1f}M parameters, {os.path.getsize(f'{a.out}/{run}/model.safetensors') / 2**20:.0f} MiB, identical after reload", flush=True)
