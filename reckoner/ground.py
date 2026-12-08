"""Visual grounding: query-token x patch similarity -> heatmap -> boxes -> overlay."""
from __future__ import annotations

import numpy as np
import torch
from PIL import Image, ImageDraw
from scipy import ndimage

N_AUG = 10   # colpali-engine appends 10 "augmentation" tokens to every query; skip them when explaining


def similarity_heatmap(q: torch.Tensor, patches: torch.Tensor, grid: tuple,
                       skip_last: int = N_AUG, pct: float = 0.90, sigma: float = 0.8, mask = None) -> np.ndarray:
    """q: (Nq, D) query token vectors; patches: (rows*cols, D). Returns a (rows, cols) map in [0, 1].
    For every query token keep only the patches above its own `pct` percentile, then sum what is left,
    so a patch lights up when many query tokens consider it one of their best matches."""
    rows, cols = grid
    if skip_last and len(q) > skip_last:
        q = q[:-skip_last]
    sims = q.float() @ patches.float().T                                  # (Nq, rows*cols)
    thr = torch.quantile(sims, pct, dim=1, keepdim=True)
    heat = (sims - thr).clamp(min=0).sum(0).view(rows, cols).numpy()
    if mask is not None:
        heat = heat * mask
    if sigma > 0:
        heat = ndimage.gaussian_filter(heat, sigma)
    return heat / (heat.max() + 1e-8)


def evidence_boxes(heat: np.ndarray, size: tuple, thresh: float = 0.5, max_boxes: int = 3, pad: float = 0.5):
    """Threshold the heatmap, take connected blobs, return [((x0, y0, x1, y1) in pixels, blob_score)]."""
    W, H = size
    rows, cols = heat.shape
    lab, n = ndimage.label(heat >= thresh)
    blobs = []
    for k in range(1, n + 1):
        ys, xs = np.where(lab == k)
        blobs.append((float(heat[lab == k].sum()), xs.min(), ys.min(), xs.max() + 1, ys.max() + 1))
    out = []
    for score, x0, y0, x1, y1 in sorted(blobs, reverse=True)[:max_boxes]:
        out.append(((int(max(0, x0 - pad) * W / cols), int(max(0, y0 - pad) * H / rows),
                     int(min(cols, x1 + pad) * W / cols), int(min(rows, y1 + pad) * H / rows)), score))
    return out


def overlay(img: Image.Image, heat: np.ndarray, boxes=(), alpha: float = 0.65) -> Image.Image:
    """Blend a yellow->red heat layer onto the page (transparent where heat is low) and draw the boxes."""
    base = np.asarray(img.convert("RGB"), dtype=np.float32)
    h = np.asarray(Image.fromarray((heat * 255).astype(np.uint8)).resize(img.size, Image.BICUBIC),
                   dtype=np.float32) / 255.0
    color = np.stack([np.full_like(h, 255), 220 - 180 * h, np.zeros_like(h)], axis=-1)
    a = (alpha * h)[..., None]
    out = Image.fromarray((base * (1 - a) + color * a).astype(np.uint8))
    d = ImageDraw.Draw(out)
    for (x0, y0, x1, y1), _ in boxes:
        d.rectangle([x0, y0, x1, y1], outline=(0, 90, 255), width=max(3, img.width // 300))
    return out

def ink_mask(img, grid, thresh=245, dilate=1):
    """(rows, cols) bool: True for patch cells that contain ink, or sit next to one that does."""
    rows, cols = grid
    a = np.asarray(img.convert("L"))
    ys = np.linspace(0, a.shape[0], rows + 1).astype(int)
    xs = np.linspace(0, a.shape[1], cols + 1).astype(int)
    ink = np.array([[a[ys[r]:ys[r + 1], xs[c]:xs[c + 1]].min() < thresh for c in range(cols)] for r in range(rows)])
    return ndimage.binary_dilation(ink, iterations=dilate) if dilate else ink