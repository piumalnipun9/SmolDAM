import json
import numpy as np
import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor
from smoldam.data.views import decode_mask, make_views
from smoldam.paths import DATA

name = "HuggingFaceTB/SmolVLM-256M-Instruct"
proc = AutoProcessor.from_pretrained(name)
proc.image_processor.do_image_splitting = False
m = AutoModelForImageTextToText.from_pretrained(name, dtype=torch.float16).cuda().eval()
r = json.loads(open(f"{DATA}/ann/dam_COCOStuff.jsonl").readline())
img = Image.open(f"{DATA}/{r['image']}").convert("RGB")
msg = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "Describe this image briefly."}]}]
prompt = proc.apply_chat_template(msg, add_generation_prompt=True)
print(repr(prompt))
inp = proc(text=[prompt], images=[[img]], return_tensors="pt").to("cuda")
print("pixel_values", inp["pixel_values"].shape, inp["pixel_values"].float().mean().item(), inp["pixel_values"].float().std().item())
ids = inp["input_ids"][0].tolist()
print(proc.tokenizer.decode(ids[:12]), "...", proc.tokenizer.decode(ids[-20:]))
out = m.generate(**{k: (v.half() if k == "pixel_values" else v) for k, v in inp.items()}, max_new_tokens=25, do_sample=False)
print("official:", proc.batch_decode(out[:, inp["input_ids"].shape[1]:], skip_special_tokens=True))
p, k = make_views(np.asarray(img), decode_mask(r["mask_rle"], r["saved_hw"]))
print("mine pixel", p.shape, p.mean().item(), p.std().item())
