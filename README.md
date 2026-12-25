# SmolDAM: Smol Describe Anything Model

A small captioner that gives each tracked object in a scene one short phrase, such as `red ceramic mug`,
`brown wallet` or `green sign reading "EXIT"`. The phrases name scene-graph nodes; a task-planning LLM reads them.
Walls, floors and ceilings are objects too. Inspired by [Describe Anything](https://arxiv.org/abs/2504.16072) (DAM)
and SmolVLM.

## Demo

[![SmolDAM demo: YOLOE names next to SmolDAM captions](assets/demo_preview.jpg)](assets/demo.mp4)

https://github.com/user-attachments/assets/c263fb08-dfca-4768-9598-894129faad6b

36 s (click to play): on seven held-out Mapillary street images, YOLOE's prompt-free class names (left) next to SmolDAM's
captions with confidences (right), on the same SAM 2.1 masks. Quoted text is yellow when the model is sure and orange when it is
not. The images were picked to show readable text and include one misread (AutoZone); see `assets/README.md` for the licence.

## Model

SmolVLM-256M parts: SigLIP-B/16-512 vision tower, pixel-shuffle connector, SmolLM2-135M decoder with LoRA (r=32).
Input per object: a focal crop (mask box plus context) and the full frame, 512 px each, each with the object's mask.
Output: a 2 to 4 word phrase (colour + name), plus quoted text only when the model can read it.
Every token's probability is available, so a caption confidence comes for free.

`scripts/train.py` options (`scripts/export_weights.py` converts a finished run to safetensors for release):

| Option | Meaning |
|---|---|
| `--fusion late` | mask features added after the frozen encoder |
| `--fusion early` | DAM style: zero-initialised conv adds the mask to the patch embeddings |
| `--fusion none` | no mask (baseline) |
| `--context concat` | the full frame's 64 tokens follow the crop's (default) |
| `--context xattn` | crop tokens cross-attend to the full frame after the encoder |
| `--context dam` | full DAM layout: gated cross-attention to the full frame after every encoder layer (needs `--fusion early`) |
| `--train-encoder` | also fine-tune the vision encoder (needs `--fusion early`) |
| `--no-full-view` | crop only |
| `--short-suffix _v3` | which caption files to train on |

Runs so far (20,000 steps, batch 32, one Quadro RTX 5000 each unless noted):

| Run | Fusion | Full frame | Encoder | Captions |
|---|---|---|---|---|
| A | late | concat | frozen | v1 (4-5 words) |
| B | none | concat | frozen | v1 |
| C | early | concat | frozen | v1 |
| D | late | none (crop only) | frozen | v1 |
| E | late | cross-attention after the encoder | frozen | v1 |
| F | late | cross-attention after the encoder | frozen | v3 |
| H | early | cross-attention in every encoder layer | fine-tuned (lr 1e-5) | v3 |

On 1,500 validation objects that never had quoted text (same objects for all runs; E was trained on the longer v1 captions,
so its word scores are not comparable):

| | E | F | H |
|---|---|---|---|
| Same object name as the target | 61% | 65% | **72%** |
| Word match (F1) | 0.48 | 0.60 | **0.67** |
| Invented or misread quoted text (of 2,102 objects) | 281 | 17 | **14** |

Single runs, no seeds repeated. In H, text above token probability 0.7 was right in 96% of 50 captions.

**Detector label as a hint (run I_hint_h).** H trained for 6,000 more steps with the object's dataset category in the prompt half of
the time, a wrong one a quarter of the time, none otherwise (`--hints 0.5 0.25 --init-from`). Same 1,500 objects:

| | Same name as the target |
|---|---|
| H | 71.7% |
| I_hint_h, no label | 71.9% |
| I_hint_h, the right category | **86.6%** |
| I_hint_h, a random wrong category | 70.7% |
| I_hint_h, YOLOE-26l's own label (838 objects have one) | 69.7% |

It ignores labels that are plainly wrong, but follows YOLOE's plausible mistakes (duck -> penguin). YOLOE's label is the target's name in only 42% of the
cases (synonyms such as couch / sofa count as different). With YOLOE's labels I_hint_h is 2.0 points below H (95% interval 0.3 to
3.8), so H stays the model to use. Reproduce: `scripts/label_yoloe.py`, then `scripts/eval_captions.py H_dam_v3 I_hint_h I_hint_h:true
I_hint_h:wrong I_hint_h:yoloe`.

## Weights

All seven runs (A to F and H) are on Hugging Face under the MIT licence:
[`piumalnipun/SmolDAM`](https://huggingface.co/piumalnipun/SmolDAM). `H_dam_v3` is the best. Load one with
`SmolDAM.from_hub("piumalnipun/SmolDAM", "H_dam_v3")`, or caption every object in your own photos:

```bash
python scripts/infer_images.py --images photo.jpg --runs H_dam_v3 --hub piumalnipun/SmolDAM --out out/
```

The captions are in the dataset [`piumalnipun/smoldam-captions`](https://huggingface.co/datasets/piumalnipun/smoldam-captions).

## Data

Objects and masks come from the Describe Anything data (COCOStuff, LVIS, OpenImages, Mapillary, SAM; PACO dropped because
it only has parts). Long DAM captions are rewritten into short ones by Qwen3-8B (text only, it never sees the image):

| Version | Style |
|---|---|
| v1 | 4 to 5 words, may include quoted text and brands |
| v2 | colour + name, 2 to 3 words; quoted text only if useful (`scripts/rewrite_captions.py --suffix _v2`) |
| v3 | v2 with every quoted text removed that neither E nor C could read (`scripts/clean_text.py`) |

Pipeline: `download_dam.py` -> `prepare_dam.py` (`stream_sam.py` for SAM) -> `rewrite_captions.py` -> `check_text.py` ->
`clean_text.py` -> `train.py` -> `eval_captions.py`. `infer_images.py` captions every object in your own images
(YOLOE boxes, SAM 2.1 masks, then any trained runs).

## Layout

```
smoldam/     model, data (views, dataset, caption rewriting rules), paths
scripts/     data preparation, training, evaluation, inference
results/     speed benchmark of SmolVLM on a Quadro RTX 5000
```

Data, the HF cache, checkpoints and logs live outside the repo, under `$SMOLDAM_DATA` (see `env.sh`).
Run `source env.sh` from the repo root first. The training GPUs are 16 GB Turing cards (fp16 only, no bf16).

## Licences

The DAM data is under the NVIDIA Noncommercial License (research use only), and the captions here are derived from it.
`infer_images.py` uses Ultralytics (YOLOE, SAM 2.1), which is AGPL-3.0. This repository has no licence file yet.
