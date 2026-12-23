"""Inference helpers shared by the scripts: whole-object filtering and captions with token probabilities."""
from __future__ import annotations

import math

import torch


def whole_objects(masks, thr: float = 0.8) -> list[int]:
    """Indices of masks that are not mostly inside a bigger kept mask (parts, duplicates), in the original order."""
    keep = []
    for i in sorted(range(len(masks)), key=lambda i: -masks[i].sum()):
        if masks[i].any() and all((masks[i] & masks[j]).sum() / masks[i].sum() < thr for j in keep):
            keep.append(i)
    return sorted(keep)


@torch.no_grad()
def caption(model, px, mk, n: int = 32, hint: str | None = None) -> dict:
    """Greedy caption of one object (px [1, V, 3, S, S], mk [1, V, S, S]) with the probability of every token.
    conf = geometric mean of the token probabilities.
    hint: a detector label (e.g. from YOLOE) for models trained with hints."""
    emb, att, _ = model.build(model.encode(px, mk), None, [hint])
    out, toks = model.lm(inputs_embeds=emb, attention_mask=att, use_cache=True), []
    for _ in range(n):
        p, t = model.lm_head(out.last_hidden_state[:, -1]).float().softmax(-1).max(-1)
        if t.item() == model.eos_id:
            break
        toks.append((t.item(), p.item()))
        att = torch.cat([att, att.new_ones(1, 1)], 1)
        out = model.lm(inputs_embeds=model._embed(t[:, None]), attention_mask=att, past_key_values=out.past_key_values,
                       use_cache=True)
    conf = math.exp(sum(math.log(max(p, 1e-9)) for _, p in toks) / max(len(toks), 1))
    return {"caption": model.tok.decode([t for t, _ in toks]).strip(), "conf": round(conf, 3),
            "tokens": [[model.tok.decode([t]), round(p, 3)] for t, p in toks]}


@torch.no_grad()
def caption_batch(model, px, mk, hints: list[str | None] | None = None, n: int = 24) -> list[dict]:
    """Greedy captions of B objects at once (px [B, V, 3, S, S], mk [B, V, S, S]), each with its token probabilities,
    like caption(). hints: a detector label per object, for models trained with hints."""
    B = px.shape[0]
    emb, att, _ = model.build(model.encode(px, mk), None, hints)
    out = model.lm(inputs_embeds=emb, attention_mask=att, use_cache=True)
    toks, probs, done = [[] for _ in range(B)], [[] for _ in range(B)], torch.zeros(B, dtype=torch.bool, device=px.device)
    for _ in range(n):
        p, t = model.lm_head(out.last_hidden_state[:, -1]).float().softmax(-1).max(-1)
        for i in range(B):
            if not done[i] and t[i].item() != model.eos_id:
                toks[i].append(t[i].item())
                probs[i].append(p[i].item())
        done |= t == model.eos_id
        if done.all():
            break
        att = torch.cat([att, att.new_ones(B, 1)], 1)
        out = model.lm(inputs_embeds=model._embed(t[:, None]), attention_mask=att, past_key_values=out.past_key_values,
                       use_cache=True)
    return [{"caption": model.tok.decode(toks[i]).strip(),
             "conf": round(math.exp(sum(math.log(max(q, 1e-9)) for q in probs[i]) / max(len(probs[i]), 1)), 3),
             "tokens": [[model.tok.decode([t]), round(q, 3)] for t, q in zip(toks[i], probs[i])]} for i in range(B)]


def quote_conf(tokens) -> list[float]:
    """Lowest token probability inside each quoted piece of a caption (its text and the closing quote), in order.
    `tokens` is the [[text, probability], ...] list from caption()."""
    out, cur, inside = [], [], False
    for text, p in tokens:
        n = text.count('"')
        if inside or n:
            cur.append(p)
        if n % 2:
            inside = not inside
            if not inside:
                out.append(min(cur[1:] or cur))
                cur = []
    return out
