"""SmolDAM model: SmolVLM parts + Describe-Anything-style mask conditioning.

    views (focal crop + full frame, each 512x512, each with the object's mask)
      -> frozen SigLIP tower (SmolVLM's B/16-512)              [N, 1024, 768]
      -> mask fusion (see below)
      -> SmolVLM connector: pixel shuffle x4 + linear             [N, 64, 576]
      -> + view-type embedding (focal / full)
      -> SmolLM2 decoder (LoRA) -> short caption

Mask fusion options (`fusion`):
  late   mask added AFTER the frozen encoder: each of the 32x32 patch tokens gets MLP(mask fraction, edge) added,
         last layer zero-initialised. The encoder output stays plain SigLIP, so the tracker can share it,
         and no gradient goes through the encoder (cheap to train).
  early  DAM style: a zero-initialised conv on the mask is added to the patch embeddings, so the encoder itself sees
         the mask. Gradients go through the frozen encoder (more memory) and its output depends on the mask.
         With context="dam" this is the full Describe Anything layout: the full frame (+ its mask) goes through the
         encoder first; the crop (+ its mask) goes through the same encoder weights, with a gated cross-attention to
         the full frame's tokens after every layer. Only the crop's tokens reach the decoder.
  none   no mask (baseline; the focal crop alone says which object is meant).
"""
from __future__ import annotations

import json
import os

import torch
import torch.utils.checkpoint
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForImageTextToText, AutoTokenizer

BASE = "HuggingFaceTB/SmolVLM-256M-Instruct"
PROMPT = "Describe the marked object in a few words."


class LateMask(nn.Module):
    """Patch-level mask features -> additive offsets for the encoder's patch tokens."""

    def __init__(self, dim: int, patch: int):
        super().__init__()
        self.patch = patch
        self.mlp = nn.Sequential(nn.Linear(2, dim), nn.GELU(), nn.Linear(dim, dim))
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, tokens, masks):
        frac = F.avg_pool2d(masks[:, None].float(), self.patch).flatten(1)        # [N, P] share of patch inside mask
        feat = torch.stack([frac, 4 * frac * (1 - frac)], -1)                     # inside, on the edge
        return tokens + self.mlp(feat.to(self.mlp[0].weight.dtype)).to(tokens.dtype)


class LateCrossAttention(nn.Module):
    """Crop tokens look up context in the full-frame tokens, after the frozen encoder (DAM does this inside the
    encoder). Both gates start at zero, so training starts from the crop-only model."""

    def __init__(self, dim: int, heads: int = 12, ffn: int = 2):
        super().__init__()
        self.heads = heads
        self.nq, self.nk, self.nf = nn.LayerNorm(dim), nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.q, self.kv, self.o = nn.Linear(dim, dim), nn.Linear(dim, 2 * dim), nn.Linear(dim, dim)
        self.ffn = nn.Sequential(nn.Linear(dim, ffn * dim), nn.GELU(), nn.Linear(ffn * dim, dim))
        self.gate_attn, self.gate_ffn = nn.Parameter(torch.zeros(1)), nn.Parameter(torch.zeros(1))

    def forward(self, x, ctx):
        split = lambda t: t.unflatten(-1, (self.heads, -1)).transpose(1, 2)
        k, v = self.kv(self.nk(ctx)).chunk(2, -1)
        h = F.scaled_dot_product_attention(split(self.q(self.nq(x))), split(k), split(v))
        x = x + self.gate_attn.tanh() * self.o(h.transpose(1, 2).flatten(2))
        return x + self.gate_ffn.tanh() * self.ffn(self.nf(x))


class SmolDAM(nn.Module):
    def __init__(self, base: str = BASE, fusion: str = "late", lora_r: int = 32, lora_alpha: int = 64,
                 dtype=torch.float16, context: str = "concat", xattn_layers: int = 2, train_encoder: bool = False):
        """context: how the full frame reaches the decoder. concat = its own 64 tokens after the crop's;
        xattn = only the crop's 64 tokens, which first cross-attend to the full frame after the encoder;
        dam = the same inside the encoder, after every layer (needs early fusion).
        train_encoder: fine-tune the vision encoder as well (fp32 weights, run under autocast)."""
        super().__init__()
        if context not in ("concat", "xattn", "dam"):
            raise ValueError(context)
        if (context == "dam" or train_encoder) and fusion != "early":
            raise ValueError("dam context and encoder training need early fusion")
        self.context = context
        vlm = AutoModelForImageTextToText.from_pretrained(base, dtype=torch.float32)
        self.tok = AutoTokenizer.from_pretrained(base)
        self.fusion = fusion
        vc = vlm.config.vision_config
        self.patch, self.img = vc.patch_size, vc.image_size
        self.vision = vlm.model.vision_model.to(torch.float32 if train_encoder else dtype).eval()
        self.vision.requires_grad_(train_encoder)
        self.connector = vlm.model.connector                                       # trained (fp32 master)
        self.lm = vlm.model.text_model
        self.lm_head = vlm.lm_head
        d_vis, d_txt = vc.hidden_size, vlm.config.text_config.hidden_size
        self.view_emb = nn.Embedding(2, d_txt)
        nn.init.zeros_(self.view_emb.weight)
        if context == "xattn":
            self.xattn = nn.ModuleList(LateCrossAttention(d_vis) for _ in range(xattn_layers))
        if context == "dam":
            self.xattn = nn.ModuleList(LateCrossAttention(d_vis) for _ in self.vision.encoder.layers)
        self._ctx = None                                                            # full-frame tokens (dam)
        if fusion == "late":
            self.mask = LateMask(d_vis, self.patch)
        elif fusion == "early":
            self.mask = nn.Conv2d(1, d_vis, self.patch, self.patch)
            nn.init.zeros_(self.mask.weight)
            nn.init.zeros_(self.mask.bias)
            self._pending_mask = None
            self.vision.embeddings.patch_embedding.register_forward_hook(self._early_hook)
            # gradients reach the mask conv through all frozen layers: recompute activations so batch 32 fits 16 GB
            for i, layer in enumerate(self.vision.encoder.layers):
                layer.forward = self._wrap_layer(layer.forward, i)
        elif fusion != "none":
            raise ValueError(fusion)

        self.lm.requires_grad_(False)
        self.lm_head.requires_grad_(False)
        if lora_r:
            from peft import LoraConfig, get_peft_model
            cfg = LoraConfig(r=lora_r, lora_alpha=lora_alpha, lora_dropout=0.05, use_dora=False,
                             target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
            self.lm = get_peft_model(self.lm, cfg)
        self.lm.to(dtype)
        for p in self.lm.parameters():   # LoRA weights train in fp32
            if p.requires_grad:
                p.data = p.data.float()
        self.lm_head.to(dtype)

        # chat frame around the image tokens, same template SmolVLM-Instruct was tuned on
        self.pre_ids = self.tok("<|im_start|>User:", add_special_tokens=False).input_ids
        self.post_ids = self.tok(f"{PROMPT}<end_of_utterance>\nAssistant:", add_special_tokens=False).input_ids
        self.open_ids = self.tok("<fake_token_around_image><global-img>", add_special_tokens=False).input_ids
        self.close_ids = self.tok("<fake_token_around_image>", add_special_tokens=False).input_ids
        self.eos_id = self.tok.convert_tokens_to_ids("<end_of_utterance>")

    # ---- vision -------------------------------------------------------------------------------------------------
    def _wrap_layer(self, fwd, i):
        def body(ctx, h, *args, **kw):
            h = fwd(h, *args, **kw)
            return h if ctx is None else self.xattn[i](h, ctx).to(h.dtype)

        def run(h, *args, **kw):
            # ctx is passed in (not read inside body): the recomputation happens after self._ctx has changed
            if torch.is_grad_enabled():
                return torch.utils.checkpoint.checkpoint(body, self._ctx, h, *args, use_reentrant=False, **kw)
            return body(self._ctx, h, *args, **kw)
        return run

    def _encode_early(self, px, mk, ctx=None):
        self._pending_mask, self._ctx = mk, ctx
        try:
            return self.vision(pixel_values=px.to(next(self.vision.parameters()).dtype)).last_hidden_state
        finally:
            self._pending_mask = self._ctx = None

    def _early_hook(self, module, inp, out):
        m = self._pending_mask
        return out if m is None else out + self.mask(m[:, None].to(self.mask.weight.dtype)).to(out.dtype)

    def encode(self, pixels: torch.Tensor, masks: torch.Tensor) -> torch.Tensor:
        """pixels [B, V, 3, S, S] (SigLIP-normalised), masks [B, V, S, S] in {0,1} -> visual tokens [B, V, 64, D]."""
        B, V = pixels.shape[:2]
        px, mk = pixels.flatten(0, 1), masks.flatten(0, 1)
        if self.context == "dam":
            assert V == 2, "dam needs the crop and the full frame"
            ctx = self._encode_early(pixels[:, 1], masks[:, 1])
            tokens, V = self._encode_early(pixels[:, 0], masks[:, 0], ctx), 1
        elif self.fusion == "early":
            tokens = self._encode_early(px, mk)
        else:
            with torch.no_grad():
                tokens = self.vision(pixel_values=px.to(next(self.vision.parameters()).dtype)).last_hidden_state
            if self.fusion == "late":
                tokens = self.mask(tokens, mk)
        tokens = tokens.float()
        if self.context == "xattn":
            assert V == 2, "xattn needs the crop and the full frame"
            x, ctx = tokens.unflatten(0, (B, V)).unbind(1)
            for layer in self.xattn:
                x = layer(x, ctx)
            tokens, V = x.float(), 1
        vis = self.connector(tokens)                                            # [B*V, 64, D]
        vis = vis + self.view_emb(torch.arange(V, device=vis.device).clamp(max=1)).repeat(B, 1)[:, None]
        return vis.view(B, V, vis.shape[1], -1)

    # ---- text -----------------------------------------------------------------------------------------------------
    def _embed(self, ids):
        return self.lm.get_input_embeddings()(ids)

    def _post(self, hint: str | None) -> list[int]:
        """Question after the images; with a detector label the prompt names it (a hint, which may be wrong)."""
        text = PROMPT if not hint else f"{PROMPT} Detector label: {hint}."
        return self.tok(f"{text}<end_of_utterance>\nAssistant:", add_special_tokens=False).input_ids

    def build(self, vis, targets: list[str] | None, hints: list[str | None] | None = None):
        """Sequence = pre + per view (<fake><global-img> 64 tokens <fake>) + post (+ target + eos).
        `hints`: optional detector label per object, written into post (left-padded, the padding is masked out).
        Returns embeds, attention mask, labels."""
        B, V, dev = vis.shape[0], vis.shape[1], vis.device
        tgt = [self.tok(" " + t, add_special_tokens=False).input_ids + [self.eos_id] for t in targets] if targets else [[]] * B
        L = max(map(len, tgt))
        posts = [self._post(h) for h in (hints or [None] * B)]
        P = max(map(len, posts))
        pad = self.tok.pad_token_id or 0
        post_ids = torch.tensor([[pad] * (P - len(p)) + p for p in posts], device=dev)
        post_att = torch.tensor([[0] * (P - len(p)) + [1] * len(p) for p in posts], device=dev)
        pre = self._embed(torch.tensor(self.pre_ids, device=dev))[None].expand(B, -1, -1)
        post = self._embed(post_ids)
        op = self._embed(torch.tensor(self.open_ids, device=dev))[None].expand(B, -1, -1)
        cl = self._embed(torch.tensor(self.close_ids, device=dev))[None].expand(B, -1, -1)
        parts = [pre]
        for v in range(V):
            parts += [op, vis[:, v].to(pre.dtype), cl]
        n_pre = sum(x.shape[1] for x in parts)
        parts.append(post)
        n_ctx = n_pre + P
        att = torch.ones(B, n_ctx + L, dtype=torch.long, device=dev)
        att[:, n_pre:n_ctx] = post_att
        labels = None
        if targets:
            ids = torch.full((B, L), pad, device=dev)
            labels = torch.full((B, n_ctx + L), -100, device=dev)
            for i, t in enumerate(tgt):                                          # right padding
                ids[i, :len(t)] = torch.tensor(t, device=dev)
                labels[i, n_ctx:n_ctx + len(t)] = ids[i, :len(t)]
                att[i, n_ctx + len(t):] = 0
            parts.append(self._embed(ids))
        return torch.cat(parts, 1), att, labels

    def forward(self, pixels, masks, targets: list[str], hints=None):
        vis = self.encode(pixels, masks)
        emb, att, labels = self.build(vis, targets, hints)
        h = self.lm(inputs_embeds=emb, attention_mask=att).last_hidden_state
        logits = self.lm_head(h[:, :-1]).float()
        return F.cross_entropy(logits.flatten(0, 1), labels[:, 1:].flatten(), ignore_index=-100)

    @torch.no_grad()
    def generate(self, pixels, masks, max_new_tokens: int = 24, hints=None) -> list[str]:
        """Greedy decoding with a KV cache."""
        vis = self.encode(pixels, masks)
        emb, att, _ = self.build(vis, None, hints)
        out = self.lm(inputs_embeds=emb, attention_mask=att, use_cache=True)
        past, B = out.past_key_values, emb.shape[0]
        nxt = self.lm_head(out.last_hidden_state[:, -1]).argmax(-1)
        gen, done = [nxt], nxt == self.eos_id
        for _ in range(max_new_tokens - 1):
            att = torch.cat([att, torch.ones(B, 1, dtype=att.dtype, device=att.device)], 1)
            out = self.lm(inputs_embeds=self._embed(nxt[:, None]), attention_mask=att, past_key_values=past, use_cache=True)
            past = out.past_key_values
            nxt = self.lm_head(out.last_hidden_state[:, -1]).argmax(-1)
            gen.append(nxt)
            done |= nxt == self.eos_id
            if done.all():
                break
        seq = torch.stack(gen, 1).tolist()
        return [self.tok.decode(s[:s.index(self.eos_id)] if self.eos_id in s else s).strip() for s in seq]

    @classmethod
    def from_run(cls, run_dir: str, weights: str | None = None, **kw):
        """Rebuild a trained model from its run folder (args.json + model.safetensors, or weights_final.pt from
        training). Returns model, args."""
        cfg = json.load(open(f"{run_dir}/args.json"))
        model = cls(cfg["base"], cfg["fusion"], cfg["lora_r"], context=cfg.get("context", "concat"),
                    train_encoder=cfg.get("train_encoder", False), **kw)
        weights = weights or ("model.safetensors" if os.path.exists(f"{run_dir}/model.safetensors") else "weights_final.pt")
        if weights.endswith(".safetensors"):
            from safetensors.torch import load_file
            sd = load_file(f"{run_dir}/{weights}")
        else:
            sd = torch.load(f"{run_dir}/{weights}", map_location="cpu")
        res = model.load_state_dict(sd, strict=False)
        need = {n for n, p in model.named_parameters() if p.requires_grad}
        assert not res.unexpected_keys and need <= set(sd), (res.unexpected_keys, need - set(sd))
        return model, cfg

    @classmethod
    def from_hub(cls, repo_id: str, run: str, revision: str | None = None, **kw):
        """Download one run (a sub-folder such as "H_dam_v3") of a Hugging Face model repo and load it."""
        from huggingface_hub import snapshot_download
        folder = snapshot_download(repo_id, allow_patterns=[f"{run}/*"], revision=revision)
        return cls.from_run(f"{folder}/{run}", **kw)

    def trainable(self):
        return [p for p in self.parameters() if p.requires_grad]
