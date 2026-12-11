"""End-to-end check: retrieval + VLM answer for questions that have `answer_contains`.
Run it in a FRESH kernel/process (it loads the model once, through app.py) with VLM_API_KEY set and a high
VLM_CALLS_PER_HOUR, e.g.  VLM_CALLS_PER_HOUR=1000 python scripts/e2e_eval.py --n 15
"""
import argparse
import importlib
import itertools
import json
import os
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def _compact(s: str) -> str:
    return re.sub(r"[\s,${}_\\]+", "", s.lower())


def _contains(answer: str, needle: str) -> bool:
    if needle.lower() in answer.lower():
        return True
    n = _compact(needle)
    return bool(n) and n in _compact(answer)


def _select_rows(rows: list[dict], n: int) -> list[dict]:
    if n <= 0 or n >= len(rows):
        return rows
    by_doc = defaultdict(list)
    for q in rows:
        by_doc[q["doc"]].append(q)
    balanced = [q for group in itertools.zip_longest(*by_doc.values()) for q in group if q is not None]
    return balanced[:n]


def _pages_from_gallery(gallery: list) -> list[int]:
    pages = []
    for _, caption in gallery or []:
        m = re.search(r"\bp\.(\d+)\b", str(caption))
        if m:
            pages.append(int(m.group(1)))
    return pages


def main(argv=None, app=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", default="eval/questions.jsonl")
    ap.add_argument("--n", type=int, default=15, help="number of questions to run (0 = all answer_contains rows)")
    ap.add_argument("--pause", type=float, default=4.0, help="seconds between VLM calls (free-tier rate limits)")
    ap.add_argument("--out", default="eval/e2e.json")
    a = ap.parse_args(argv)

    with open(a.questions, encoding="utf-8") as f:
        all_rows = [json.loads(line) for line in f if line.strip() and json.loads(line).get("answer_contains")]
    rows = _select_rows(all_rows, a.n)
    if not rows:
        sys.exit(f"No questions with `answer_contains` found in {a.questions}.")

    app = app or importlib.import_module("app")
    if app.VLM_CLIENT is None:
        sys.exit("app.VLM_CLIENT is None - set VLM_API_KEY before running e2e_eval.py.")
    indexed_docs = {d["id"] for d in app.SHOWCASE.docs}
    missing_docs = sorted({q["doc"] for q in rows} - indexed_docs)
    if missing_docs:
        sys.exit(f"Docs missing from SHOWCASE: {missing_docs} (available: {sorted(indexed_docs)})")

    results, ok, abstained, errors, ret_hits = [], 0, 0, 0, 0
    for idx, q in enumerate(rows, 1):
        t = time.perf_counter()
        try:
            answer, gallery, info = app.ask(app.SHOWCASE, q["question"], q["doc"], False, True, None)
            failed = "VLM call failed" in info or "VLM answer skipped" in info
        except Exception as e:
            answer, gallery, info = "", [], f"Exception: {type(e).__name__}: {e}"
            failed = True
        dt = time.perf_counter() - t

        retrieved = _pages_from_gallery(gallery)
        gold = q.get("gold_pages", [])
        ret_hit = bool(set(retrieved) & set(gold))
        missing = [s for s in q["answer_contains"] if not _contains(answer, s)]
        hit = (not failed) and (not missing)
        gone = (not failed) and ("not found in the retrieved pages" in answer.lower())

        ok, abstained, errors, ret_hits = ok + hit, abstained + gone, errors + failed, ret_hits + ret_hit
        status = "OK" if hit else ("ERROR" if failed else ("ABSTAINED" if gone else "MISS"))
        results.append({
            "id": q["id"],
            "doc": q["doc"],
            "ok": hit,
            "abstained": gone,
            "vlm_error": failed,
            "ret_hit": ret_hit,
            "retrieved_pages": retrieved,
            "gold_pages": gold,
            "missing": missing,
            "seconds": round(dt, 1),
            "answer_preview": answer[:240],
        })
        extra = f" missing={missing}" if status == "MISS" else ""
        print(f"[{idx:02d}/{len(rows):02d}] {q['id']:4s} ({q['doc']:10s}) {status:9s} ret={retrieved} gold={gold} {dt:.1f}s{extra}")
        if a.pause > 0 and idx < len(rows):
            time.sleep(a.pause)

    summary = {
        "n": len(rows),
        "key_facts_present": ok,
        "abstained": abstained,
        "vlm_errors": errors,
        "retrieval_hits": ret_hits,
        "results": results,
    }
    if os.path.dirname(a.out):
        os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=1)
    print(f"key facts present: {ok}/{len(rows)} | retrieval@3: {ret_hits}/{len(rows)} | abstained: {abstained} | VLM errors: {errors}")
    return summary


if __name__ == "__main__":
    main()