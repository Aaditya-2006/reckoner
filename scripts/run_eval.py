"""Retrieval benchmark: text-RAG baselines vs Reckoner late interaction (page-level Recall@1/@3, MRR, latency).

    python scripts/run_eval.py --questions eval/questions.jsonl --pdf-dir pdfs --showcase data/showcase --out eval
questions.jsonl: {"id": "a04", "doc": "atmega328p", "question": "...", "gold_pages": [18], "type": "table|figure|text|compound"}
"""
import argparse
import json
import os
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from reckoner.pdfio import page_texts, render_pdf


def tok(s: str) -> list[str]:
    return re.findall(r"[a-z0-9]+(?:[._+-][a-z0-9]+)*", s.lower())


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson interval - honest error bars for small question sets."""
    if n == 0:
        return 0.0, 0.0
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / d
    return max(0.0, round(c - h, 3)), min(1.0, round(c + h, 3))


def _cuda_sync():
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.synchronize()
    except ImportError:
        pass


def evaluate(methods: dict, questions: list[dict]) -> dict:
    """methods: name -> fn(question_dict) -> ranked list of 1-based page numbers (within question['doc'])."""
    if not questions:
        raise ValueError("No questions loaded to evaluate.")
    out = {}
    for name, fn in methods.items():
        rr, lat, h1, h3, by = [], [], 0, 0, defaultdict(lambda: [0, 0, 0])
        for q in questions:
            _cuda_sync()
            t = time.perf_counter()
            ranked = fn(q)
            _cuda_sync()
            lat.append((time.perf_counter() - t) * 1000)
            gold = set(q["gold_pages"])
            rank = next((i for i, p in enumerate(ranked, 1) if p in gold), None)
            a, b = rank == 1, rank is not None and rank <= 3
            h1, h3 = h1 + a, h3 + b
            rr.append(1 / rank if rank else 0.0)
            s = by[q.get("type", "all")]
            s[0] += a
            s[1] += b
            s[2] += 1
        n = len(questions)
        out[name] = {
            "recall@1": round(h1 / n, 3),
            "recall@3": round(h3 / n, 3),
            "mrr": round(float(np.mean(rr)), 3),
            "recall@1_ci95": wilson(h1, n),
            "p50_ms": round(float(np.percentile(lat, 50))),
            "p95_ms": round(float(np.percentile(lat, 95))),
            "by_type": {
                t: {"recall@1": round(a / m, 3), "recall@3": round(b / m, 3), "n": m}
                for t, (a, b, m) in sorted(by.items())
            },
        }
    return out


# ------------------------------------------------------------------------------- baselines
def make_bm25(texts_by_doc: dict[str, list[str]]):
    from rank_bm25 import BM25Okapi
    bm = {d: BM25Okapi([tok(t) or ["_"] for t in ts]) for d, ts in texts_by_doc.items()}
    return lambda q: [int(i) + 1 for i in np.argsort(-bm[q["doc"]].get_scores(tok(q["question"])))]


def make_dense(
    texts_by_doc: dict[str, list[str]],
    name: str = "BAAI/bge-small-en-v1.5",
    words: int = 180,
    stride: int = 120,
):
    from sentence_transformers import SentenceTransformer
    m, chunks = SentenceTransformer(name), {}
    for d, ts in texts_by_doc.items():
        cs, pg = [], []
        for p, t in enumerate(ts, 1):
            w = t.split() or ["_"]
            for s in range(0, len(w), stride):
                cs.append(" ".join(w[s:s + words]))
                pg.append(p)
        chunks[d] = (np.array(pg), m.encode(cs, normalize_embeddings=True, batch_size=32, show_progress_bar=False))

    def fn(q):
        pg, E = chunks[q["doc"]]
        v = m.encode(
            "Represent this sentence for searching relevant passages: " + q["question"],
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        best = {}
        for p, s in zip(pg, E @ v):
            best[int(p)] = max(best.get(int(p), -1.0), float(s))
        return sorted(best, key=best.get, reverse=True)
    return fn


def ocr_texts(pdf: str, cache: str, expected_pages: int | None = None) -> list[str]:
    if os.path.exists(cache):
        with open(cache, encoding="utf-8") as f:
            cached = json.load(f)
        if expected_pages is None or len(cached) == expected_pages:
            return cached
        print(f"[ocr] {cache} has {len(cached)} pages != {expected_pages}; regenerating OCR cache")
    import pytesseract                                   # needs the tesseract binary: apt-get install tesseract-ocr
    imgs, _ = render_pdf(pdf, dpi=200)
    texts = [pytesseract.image_to_string(im) for im in imgs]
    with open(cache, "w", encoding="utf-8") as f:
        json.dump(texts, f)
    return texts


# ------------------------------------------------------------------------------- Reckoner variants
def make_reckoner(lib, retriever, mode: str, prefilter_k: int = 8):
    def fn(q):
        doc_id = q["doc"]
        allowed = lib.doc_mask(doc_id)
        k = int(allowed.sum()) if allowed is not None else lib.index.n_pages
        qv = retriever.encode_query(q["question"])      # encoding time is part of the measured latency
        hits = lib.index.search(qv, k=k, mode=mode, prefilter_k=min(prefilter_k, k), allowed=allowed)
        return [lib.index.meta[i]["page"] for i, _ in hits if lib.index.meta[i]["doc_id"] == doc_id]
    return fn


def plot(res: dict, path: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names, x = list(res), np.arange(len(res))
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.bar(x - 0.2, [res[n]["recall@1"] for n in names], 0.4, label="Recall@1")
    ax.bar(x + 0.2, [res[n]["recall@3"] for n in names], 0.4, label="Recall@3")
    ax.set_xticks(x, names, rotation=20, ha="right")
    ax.set_ylim(0, 1.05)
    ax.legend()
    ax.set_title("Page retrieval on diagram/table-heavy questions")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def try_make(name, factory, methods):
    """Add a method, or skip it with a message if a dependency is missing (no tesseract binary, broken import...)."""
    try:
        methods[name] = factory()
    except Exception as e:
        print(f"[skip] {name}: {type(e).__name__}: {e}")


def main(argv=None, retriever=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", default="eval/questions.jsonl")
    ap.add_argument("--pdf-dir", default="pdfs")
    ap.add_argument("--showcase", default="data/showcase")
    ap.add_argument("--out", default="eval")
    ap.add_argument("--prefilter-k", type=int, default=8, help="stage-1 candidate cap for two_stage search")
    ap.add_argument("--limit", type=int, default=0, help="only the first N questions (e.g. for a slow CPU latency run)")
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    with open(a.questions, encoding="utf-8") as f:
        questions = [json.loads(l) for l in f if l.strip()]
    if a.limit:
        questions = questions[: a.limit]
    bad = [q["id"] for q in questions if not q.get("gold_pages") or 0 in q["gold_pages"]]
    if bad:
        sys.exit(f"Questions without real gold pages: {bad}. Run scripts/label_tools.py check first.")

    docs = sorted({q["doc"] for q in questions})
    native = {}
    for d in docs:
        pdf_path = os.path.join(a.pdf_dir, f"{d}.pdf")
        if not os.path.exists(pdf_path):
            sys.exit(f"Missing PDF for doc '{d}': {pdf_path}")
        native[d] = page_texts(pdf_path)

    from reckoner.library import Library
    lib = Library.from_folder(a.showcase)

    indexed_counts = defaultdict(int)
    for m in lib.index.meta:
        indexed_counts[m["doc_id"]] += 1
    for d in docs:
        if indexed_counts[d] == 0:
            sys.exit(f"Document '{d}' is in {a.questions} but missing from showcase index at {a.showcase}.")
        if indexed_counts[d] != len(native[d]):
            sys.exit(
                f"Page count mismatch for '{d}': showcase index has {indexed_counts[d]} pages, "
                f"but {os.path.join(a.pdf_dir, d + '.pdf')} has {len(native[d])} pages."
            )

    if retriever is None:
        from reckoner.config import SETTINGS as S
        from reckoner.encoder import Retriever
        retriever = Retriever.load(S.retriever_id)
    retriever.encode_query("warm up")                     # keep CUDA start-up out of the latency numbers
    _cuda_sync()

    methods = {}
    try_make("BM25 (native text)", lambda: make_bm25(native), methods)
    try_make(
        "BM25 (Tesseract OCR)",
        lambda: make_bm25(
            {
                d: ocr_texts(
                    os.path.join(a.pdf_dir, f"{d}.pdf"),
                    os.path.join(a.out, f"ocr_{d}.json"),
                    expected_pages=len(native[d]),
                )
                for d in docs
            }
        ),
        methods,
    )
    try_make("Dense text (bge-small)", lambda: make_dense(native), methods)
    for label, mode in (
        ("Reckoner: 1 vector/page", "global"),
        ("Reckoner: MaxSim (full)", "full"),
        ("Reckoner: two-stage", "two_stage"),
    ):
        methods[label] = make_reckoner(lib, retriever, mode, prefilter_k=a.prefilter_k)

    res = evaluate(methods, questions)
    with open(os.path.join(a.out, "results.json"), "w", encoding="utf-8") as f:
        json.dump({"n": len(questions), "n_docs": len(docs), "methods": res}, f, indent=1)
    plot(res, os.path.join(a.out, "results.png"))

    for k, v in res.items():
        print(
            f"{k:26s} R@1 {v['recall@1']:.2f} {tuple(v['recall@1_ci95'])}  "
            f"R@3 {v['recall@3']:.2f}  MRR {v['mrr']:.2f}  p50 {v['p50_ms']} ms  p95 {v['p95_ms']} ms"
        )
    print("\nRecall@1 by question type:")
    for k, v in res.items():
        parts = "  ".join(f"{t}={s['recall@1']:.2f} (n={s['n']})" for t, s in v["by_type"].items())
        print(f"  {k:26s} {parts}")
    return res


if __name__ == "__main__":
    main()