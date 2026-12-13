"""Inference speed of the parts SmolDAM is built from, on the current GPU (fp16).

A. Vision encoders, ms per crop: the SmolVLM SigLIP tower (B/16 at 512) vs the tracker's SigLIP so400m/14-384.
B. Whole SmolVLM caption pass (encoder + 64 tokens per view + 15 generated tokens), for batch sizes and K views.
   This is a pessimistic stand-in for SmolDAM: SmolDAM's resampler cuts K x 64 view tokens down to 32.

Usage: python scripts/bench_speed.py [--models HuggingFaceTB/SmolVLM-256M-Instruct ...] [--out results.json]
"""
import argparse
import json
import time

import numpy as np
import torch
from PIL import Image
from transformers import AutoModel, AutoModelForImageTextToText, AutoProcessor


def timed(fn, warmup=3, reps=10):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(reps):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t) / reps


@torch.no_grad()
def bench_encoders(vlm_name, dev):
    out = {}
    vlm = AutoModelForImageTextToText.from_pretrained(vlm_name, dtype=torch.float16).to(dev).eval()
    tower = vlm.model.vision_model
    size = vlm.config.vision_config.image_size
    so = AutoModel.from_pretrained("google/siglip-so400m-patch14-384", dtype=torch.float16).vision_model.to(dev).eval()
    for name, enc, s in [(f"smolvlm_siglip_b16_{size}", tower, size), ("siglip_so400m_384", so, 384)]:
        params = sum(p.numel() for p in enc.parameters()) / 1e6
        for bs in [1, 4, 16, 64]:
            x = torch.randn(bs, 3, s, s, device=dev, dtype=torch.float16)
            ms = timed(lambda: enc(pixel_values=x)) * 1000
            out[f"{name}/bs{bs}"] = {"ms_per_batch": ms, "ms_per_crop": ms / bs, "params_M": params}
            print(f"{name:28s} bs={bs:3d}  {ms:7.1f} ms/batch  {ms / bs:6.2f} ms/crop  ({params:.0f}M params)", flush=True)
    del vlm, so
    torch.cuda.empty_cache()
    return out


@torch.no_grad()
def bench_caption(name, dev, new_tokens=15):
    out = {}
    proc = AutoProcessor.from_pretrained(name)
    proc.image_processor.do_image_splitting = False      # one 512 view -> 64 tokens
    proc.tokenizer.padding_side = "left"
    model = AutoModelForImageTextToText.from_pretrained(name, dtype=torch.float16, attn_implementation="sdpa").to(dev).eval()
    rng = np.random.default_rng(0)
    img = Image.fromarray(rng.integers(0, 255, (512, 512, 3), dtype=np.uint8))
    for k in [1, 4]:
        msg = [{"role": "user", "content": [{"type": "image"}] * k + [{"type": "text", "text": "Name the object briefly."}]}]
        prompt = proc.apply_chat_template(msg, add_generation_prompt=True)
        for bs in [1, 8, 16]:
            inp = proc(text=[prompt] * bs, images=[[img] * k] * bs, return_tensors="pt", padding=True).to(dev)
            inp["pixel_values"] = inp["pixel_values"].half()
            gen = lambda: model.generate(**inp, max_new_tokens=new_tokens, min_new_tokens=new_tokens, do_sample=False)
            s = timed(gen, warmup=2, reps=5)
            prefill = inp["input_ids"].shape[1]
            out[f"{name.split('/')[-1]}/K{k}/bs{bs}"] = {"s_per_batch": s, "ms_per_object": s * 1000 / bs, "prompt_tokens": prefill}
            print(f"{name.split('/')[-1]:24s} K={k} bs={bs:2d}  prompt={prefill:4d} tok  {s * 1000:7.1f} ms/batch  "
                  f"{s * 1000 / bs:6.1f} ms/object", flush=True)
    del model
    torch.cuda.empty_cache()
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["HuggingFaceTB/SmolVLM-256M-Instruct", "HuggingFaceTB/SmolVLM-500M-Instruct"])
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    dev = "cuda"
    print(torch.cuda.get_device_name(0), flush=True)
    res = {"gpu": torch.cuda.get_device_name(0), "encoders": bench_encoders(a.models[0], dev), "caption": {}}
    for m in a.models:
        res["caption"].update(bench_caption(m, dev))
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)
