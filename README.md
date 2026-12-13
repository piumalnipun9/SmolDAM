# SmolDAM: Smol Describe Anything Model

A small model that gives each tracked object in a scene a short caption, such as
`black mesh office chair` or `green exit sign reading "EXIT"`. The captions name scene-graph nodes,
and a task-planning LLM reads them later. Walls, floors and ceilings are described too.

## Design (planned)

- **Inputs per track:** the K best views. Each view gives a focal crop around the mask, the mask itself and the full frame.
- **Vision:** frozen SigLIP (the SmolVLM B/16-512 tower). The mask is added with a zero-initialised mask embedding,
  following Describe Anything (DAM). The tracker can share this encoder.
- **Compression:** pixel shuffle (as in SmolVLM), then a resampler over all K views.
- **Text on objects:** OCR text from the best crop is passed in the prompt; the model copies clearly readable text.
- **Decoder:** SmolLM2 (from SmolVLM-256M/500M) with LoRA.
- **Output:** one short natural phrase (2 to 10 words).

## Layout

```
smoldam/     package (model, data, training, evaluation)
scripts/     data download / preparation, benchmarks
configs/     experiment configs
```

Data, the HF cache, checkpoints and logs live outside the repo, in `/mnt/ravindu/rvk_HDD/SmolDAM`
(elgin's root disk is full). The repo itself is `/mnt/ravindu/rvk_HDD/SmolDAM/code`, linked from `~/Piumal/lora/SmolDAM`. Run `source env.sh` from the repo root first. GPUs: 2 and 0 (GPU 1 is faulty).

## Data

| Source | Use |
|---|---|
| Describe Anything DLC data (COCOStuff, LVIS, PACO, OpenImages, SAM, Mapillary) | object masks + detailed captions, rewritten into short phrases |

The DAM data is under the NVIDIA Noncommercial License: research use only.
