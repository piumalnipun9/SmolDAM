"""Cut the model's views for one object: a focal crop around the mask and the full frame, both 512x512 with masks.

Focal crop: the mask's box grown by `context` on each side, made square, at least `min_side` px and at most the
frame's longer side (in the stored image), resized to 512. Full frame: whole image, padded to a square (pad = grey, i.e. 0 after SigLIP normalisation).
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

S = 512


def decode_mask(rle: dict, saved_hw) -> np.ndarray:
    from pycocotools import mask as mask_utils   # only the training data needs it
    r = dict(rle)
    if isinstance(r["counts"], str):
        r["counts"] = r["counts"].encode()
    m = mask_utils.decode(r)                                       # at original size
    if tuple(m.shape) != tuple(saved_hw):
        m = np.asarray(Image.fromarray(m * 255).resize(saved_hw[::-1], Image.NEAREST)) > 127
    return m.astype(bool)


def _to_tensor(img: np.ndarray) -> torch.Tensor:
    return (torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1).float() / 255 - 0.5) / 0.5


def focal_box(m: np.ndarray, context: float = 0.3, min_side: int = 48):
    ys, xs = np.nonzero(m)
    if len(xs) == 0:
        return 0, 0, m.shape[1], m.shape[0]
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    side = max(x1 - x0, y1 - y0) * (1 + 2 * context)
    side = min(max(side, min_side), max(m.shape))             # never larger than the full frame
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    return int(round(cx - side / 2)), int(round(cy - side / 2)), int(round(cx + side / 2)), int(round(cy + side / 2))


def crop_pad(arr: np.ndarray, box, fill=0):
    """Crop with zero padding outside the image (box may stick out)."""
    x0, y0, x1, y1 = box
    h, w = arr.shape[:2]
    out = np.full((y1 - y0, x1 - x0) + arr.shape[2:], fill, arr.dtype)
    sx0, sy0, sx1, sy1 = max(x0, 0), max(y0, 0), min(x1, w), min(y1, h)
    if sx1 > sx0 and sy1 > sy0:
        out[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = arr[sy0:sy1, sx0:sx1]
    return out


def square_box(h: int, w: int):
    side = max(h, w)
    return (w - side) // 2, (h - side) // 2, (w - side) // 2 + side, (h - side) // 2 + side


def make_views(img: np.ndarray, m: np.ndarray, context: float = 0.3, full: bool = True):
    """img [H, W, 3] uint8, m [H, W] bool -> pixels [V, 3, S, S], masks [V, S, S] (V = 2 with the full frame)."""
    boxes = [focal_box(m, context)] + ([square_box(*m.shape)] if full else [])
    px, mk = [], []
    for b in boxes:
        ci = crop_pad(img, b, fill=128)
        cm = crop_pad(m.astype(np.uint8), b)
        px.append(_to_tensor(np.asarray(Image.fromarray(ci).resize((S, S), Image.BICUBIC))))
        mt = torch.from_numpy(cm).float()[None, None]
        mk.append(F.interpolate(mt, size=(S, S), mode="area")[0, 0] > 0.5)
    return torch.stack(px), torch.stack(mk)
