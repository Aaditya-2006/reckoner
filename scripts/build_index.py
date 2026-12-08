"""Offline indexing (run on a GPU: Kaggle / Colab). PDFs -> page images -> ColQwen embeddings -> index folder.

    python scripts/build_index.py --manifest showcase.json --out data/showcase
"""
import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tqdm import tqdm

from reckoner.config import SETTINGS as S
from reckoner.index import PageIndex
from reckoner.library import QueryCache
from reckoner.pdfio import render_pdf


def build_showcase(manifest: dict, out: str, retriever, chunk: int = 8) -> dict:
    os.makedirs(out, exist_ok=True)
    for d in manifest["docs"]:
        images, labels = render_pdf(d["pdf"], dpi=S.render_dpi, max_edge=S.max_edge_px)
        folder = os.path.join(out, d["id"])
        os.makedirs(os.path.join(folder, "pages"), exist_ok=True)
        meta = []
        for i, (img, lab) in enumerate(zip(images, labels), start=1):
            rel = f"pages/{i:04d}.webp"
            img.save(os.path.join(folder, rel), "WEBP", quality=85)
            meta.append({"doc_id": d["id"], "doc_title": d["title"], "page": i, "label": lab, "image": rel})
        embs = []
        for s in tqdm(range(0, len(images), chunk), desc=d["id"]):
            embs += retriever.encode_pages(images[s:s + chunk], batch_size=2)
        PageIndex.from_embeddings(embs, meta).save(folder)
        d["n_pages"] = len(images)
        d.pop("pdf")                                   # do not ship local paths
    QueryCache.save(out, [e["q"] for e in manifest.get("examples", [])], retriever.encode_query)
    with open(os.path.join(out, "showcase.json"), "w") as f:
        json.dump(manifest, f, indent=1)
    return manifest


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="showcase.json")
    ap.add_argument("--out", default="data/showcase")
    args = ap.parse_args()
    from reckoner.encoder import Retriever
    build_showcase(json.load(open(args.manifest)), args.out, Retriever.load(S.retriever_id))