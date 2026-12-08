"""Showcase library: download from the Hub, load every document into one PageIndex, cache example queries."""
from __future__ import annotations

import json
import os

import torch
from PIL import Image
from safetensors.torch import load_file, save_file

from .index import PageIndex


class QueryCache:
    """Pre-computed query embeddings for the example questions: instant, and costs no GPU."""
    def __init__(self, folder: str):
        self.t, self.keys = {}, {}
        p = os.path.join(folder, "queries.safetensors")
        if os.path.exists(p):
            self.t = load_file(p)
            with open(os.path.join(folder, "queries.json")) as f:
                self.keys = json.load(f)

    def get(self, text: str):
        k = self.keys.get(text.strip())
        return self.t[k].float() if k else None

    @staticmethod
    def save(folder: str, texts: list[str], encode) -> None:
        save_file({f"q{i}": encode(t).half().contiguous() for i, t in enumerate(texts)},
                  os.path.join(folder, "queries.safetensors"))
        with open(os.path.join(folder, "queries.json"), "w") as f:
            json.dump({t.strip(): f"q{i}" for i, t in enumerate(texts)}, f)


class Library:
    """A PageIndex + the documents it contains + a way to load page images."""
    def __init__(self, index: PageIndex, docs: list[dict], cache: QueryCache | None = None):
        self.index, self.docs, self.cache = index, docs, cache

    @classmethod
    def from_folder(cls, folder: str) -> "Library":
        with open(os.path.join(folder, "showcase.json")) as f:
            manifest = json.load(f)
        parts = []
        for d in manifest["docs"]:
            part = PageIndex.load(os.path.join(folder, d["id"]))
            for m in part.meta:
                m["path"] = os.path.join(folder, d["id"], m["image"])
            parts.append(part)
        lib = cls(PageIndex.concat(parts), manifest["docs"], QueryCache(folder))
        lib.examples = manifest.get("examples", [])
        return lib

    def doc_mask(self, doc_id: str | None) -> torch.Tensor | None:
        if not doc_id:
            return None
        return torch.tensor([m["doc_id"] == doc_id for m in self.index.meta])

    def image(self, i: int) -> Image.Image:
        return Image.open(self.index.meta[i]["path"]).convert("RGB")


def download_showcase(repo_id: str, folder: str) -> None:
    from huggingface_hub import snapshot_download
    snapshot_download(repo_id=repo_id, repo_type="dataset", local_dir=folder)