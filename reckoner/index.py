"""Multi-vector page index: build, save/load, MaxSim search with an optional two-stage prefilter."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file


@dataclass
class PageEmbedding:
    vecs: torch.Tensor      # (n_tokens, D) fp16 - L2-normalised token embeddings of ONE page
    img_mask: torch.Tensor  # (n_tokens,) bool - True where the token is an image patch
    grid: tuple             # (rows, cols) of the patch grid; rows * cols == img_mask.sum()


def _maxsim(q: torch.Tensor, vecs: torch.Tensor, offsets: torch.Tensor, chunk: int = 256) -> torch.Tensor:
    """ColBERT-style MaxSim for every page: sum over query tokens of the best-matching vector.
    q: (Nq, D); vecs: (T, D) all pages concatenated; offsets: (N+1,) page boundaries. Returns (N,)."""
    out, n = [], len(offsets) - 1
    for p0 in range(0, n, chunk):                       # chunk pages to bound the (Nq x T) matrix
        p1 = min(p0 + chunk, n)
        a, b = int(offsets[p0]), int(offsets[p1])
        lens = (offsets[p0 + 1:p1 + 1] - offsets[p0:p1]).tolist()
        sims = q @ vecs[a:b].T                          # (Nq, tokens in this chunk)
        out.append(torch.stack([s.max(dim=1).values for s in sims.split(lens, dim=1)], dim=1).sum(0))
    return torch.cat(out)


class PageIndex:
    def __init__(self, vecs, offsets, img_mask, grids, meta):
        self.vecs, self.offsets, self.img_mask = vecs, offsets, img_mask.bool()
        self.grids, self.meta = grids.to(torch.int64), meta
        self.n_pages = len(meta)
        self._prepare()

    # ---------------------------------------------------------------- build
    @classmethod
    def from_embeddings(cls, embs: list[PageEmbedding], meta: list[dict]) -> "PageIndex":
        lens = torch.tensor([len(e.vecs) for e in embs])
        offsets = torch.cat([torch.zeros(1, dtype=torch.long), lens.cumsum(0)])
        return cls(torch.cat([e.vecs for e in embs]).half(), offsets,
                   torch.cat([e.img_mask for e in embs]), torch.tensor([e.grid for e in embs]), meta)

    @classmethod
    def concat(cls, parts: list["PageIndex"]) -> "PageIndex":
        lens = torch.cat([p.offsets[1:] - p.offsets[:-1] for p in parts])
        offsets = torch.cat([torch.zeros(1, dtype=torch.long), lens.cumsum(0)])
        return cls(torch.cat([p.vecs for p in parts]), offsets, torch.cat([p.img_mask for p in parts]),
                   torch.cat([p.grids for p in parts]), sum([p.meta for p in parts], []))

    def _prepare(self):
        """float32 working copy + cheap first-stage vectors (row/column mean-pooled patch grids)."""
        self._f32 = self.vecs.float()
        D = self._f32.shape[1]
        pooled, p_off, gmean = [], [0], []
        for i in range(self.n_pages):
            a, b = int(self.offsets[i]), int(self.offsets[i + 1])
            gh, gw = (int(x) for x in self.grids[i])
            v = self._f32[a:b][self.img_mask[a:b]]                     # (gh*gw, D) image patches only
            g = v.view(gh, gw, D)
            pooled += [F.normalize(g.mean(1), dim=-1), F.normalize(g.mean(0), dim=-1)]   # gh row + gw column vectors
            p_off.append(p_off[-1] + gh + gw)
            gmean.append(F.normalize(v.mean(0), dim=-1))
        self.pooled, self.pooled_off = torch.cat(pooled), torch.tensor(p_off)
        self.gmean = torch.stack(gmean)                                # one vector per page (the "dense fallback")

    # --------------------------------------------------------------- search
    def search(self, q: torch.Tensor, k: int = 3, mode: str = "two_stage",
               prefilter_k: int = 20, allowed: torch.Tensor | None = None) -> list[tuple[int, float]]:
        """Return [(page_idx, score)] best-first. mode: 'global' | 'full' | 'two_stage'.
        allowed: optional (n_pages,) bool mask, e.g. to restrict the search to one document."""
        q = q.float()
        neg = torch.full((self.n_pages,), float("-inf"))
        ok = torch.ones(self.n_pages, dtype=torch.bool) if allowed is None else allowed
        if mode == "global":
            scores = self.gmean @ F.normalize(q.mean(0), dim=-1)
        elif mode == "full":
            scores = _maxsim(q, self._f32, self.offsets)
        elif mode == "two_stage":
            s1 = _maxsim(q, self.pooled, self.pooled_off).masked_fill(~ok, float("-inf"))
            cand = s1.topk(min(prefilter_k, self.n_pages)).indices
            cand = cand[~torch.isinf(s1[cand])]
            exact = torch.stack([(q @ self._f32[int(self.offsets[i]):int(self.offsets[i + 1])].T).max(1).values.sum()
                                 for i in cand.tolist()]) if len(cand) else torch.empty(0)
            scores = neg.clone()
            scores[cand] = exact
        else:
            raise ValueError(mode)
        scores = scores.masked_fill(~ok, float("-inf"))
        top = scores.topk(min(k, self.n_pages))
        return [(int(i), float(s)) for s, i in zip(top.values, top.indices) if torch.isfinite(s)]

    def patches(self, i: int):
        """Image-patch vectors of page i (float32, (gh*gw, D)) and its (rows, cols) grid."""
        a, b = int(self.offsets[i]), int(self.offsets[i + 1])
        return self._f32[a:b][self.img_mask[a:b]], tuple(int(x) for x in self.grids[i])

    # ------------------------------------------------------------------ I/O
    def save(self, folder: str):
        os.makedirs(folder, exist_ok=True)
        save_file({"vecs": self.vecs.contiguous(), "offsets": self.offsets.contiguous(),
                   "img_mask": self.img_mask.to(torch.uint8), "grids": self.grids.to(torch.int32)},
                  os.path.join(folder, "index.safetensors"))
        with open(os.path.join(folder, "meta.json"), "w") as f:
            json.dump(self.meta, f)

    @classmethod
    def load(cls, folder: str) -> "PageIndex":
        t = load_file(os.path.join(folder, "index.safetensors"))
        with open(os.path.join(folder, "meta.json")) as f:
            meta = json.load(f)
        return cls(t["vecs"], t["offsets"], t["img_mask"].bool(), t["grids"], meta)


def merge_hits(hit_lists: list[list[tuple[int, float]]], max_pages: int = 3) -> list[int]:
    """Round-robin merge of ranked lists (one per sub-question); dedupes pages, keeps order of first appearance."""
    seen, out = set(), []
    for rank in range(max((len(h) for h in hit_lists), default=0)):
        for hits in hit_lists:
            if rank < len(hits) and hits[rank][0] not in seen:
                seen.add(hits[rank][0])
                out.append(hits[rank][0])
    return out[:max_pages]