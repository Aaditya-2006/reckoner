"""Helpers for labelling and validating the evaluation set (needs only PyMuPDF).

  python scripts/label_tools.py find  pdfs/atmega328p.pdf "ADMUX" "TCCR1A"      # which pages mention these words?
  python scripts/label_tools.py show  pdfs/atmega328p.pdf 18                    # writes atmega328p_page_18.png
  python scripts/label_tools.py check eval/questions.jsonl pdfs                 # validate before spending GPU time
"""
import collections
import json
import os
import re
import sys

import pymupdf

TYPES = {"table", "figure", "text", "compound"}
STOP = set(
    "the a an of in on to for and or is are was were what which how does do did with from that this "
    "there their it its be by as at into than then show where find list give".split()
)


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).lower()


def words(s: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", s.lower()) if len(w) > 3 and w not in STOP}


def find(pdf: str, terms: list[str]) -> None:
    with pymupdf.open(pdf) as doc:
        texts = [_norm(p.get_text()) for p in doc]
    for t in terms:
        needle = _norm(t)
        hits = sorted(
            ((i + 1, x.count(needle)) for i, x in enumerate(texts) if needle in x),
            key=lambda h: -h[1],
        )
        print(f"{t!r}: " + (", ".join(f"p.{p} (x{n})" for p, n in hits[:15]) or "no text-layer match - look at the page image"))


def show(pdf: str, page: int, dpi: int = 130) -> None:
    stem = os.path.splitext(os.path.basename(pdf))[0]
    with pymupdf.open(pdf) as doc:
        if not 1 <= page <= len(doc):
            raise SystemExit(f"Page {page} out of range for {pdf} (1..{len(doc)})")
        out = f"{stem}_page_{page}.png"
        doc[page - 1].get_pixmap(dpi=dpi).save(out)
    print("wrote", out)


def check(qfile: str, pdf_dir: str) -> int:
    errors, todo, ac_notes, seen, counts, overlaps, cache = [], [], [], set(), collections.Counter(), [], {}
    with open(qfile, encoding="utf-8") as f:
        lines = list(f)

    for n, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            q = json.loads(line)
        except json.JSONDecodeError as e:
            errors.append(f"line {n}: invalid JSON ({e})")
            continue
        qid = q.get("id", f"line{n}")
        missing = [k for k in ("id", "doc", "question", "gold_pages", "type") if k not in q]
        if missing:
            errors.append(f"{qid}: missing {missing}")
            continue
        if qid in seen:
            errors.append(f"{qid}: duplicate id")
        seen.add(qid)
        if q["type"] not in TYPES:
            errors.append(f"{qid}: type must be one of {sorted(TYPES)}")
        pdf = os.path.join(pdf_dir, q["doc"] + ".pdf")
        if not os.path.exists(pdf):
            errors.append(f"{qid}: {pdf} not found (doc must equal the PDF file name without .pdf)")
            continue
        if pdf not in cache:
            with pymupdf.open(pdf) as doc:
                cache[pdf] = [p.get_text() for p in doc]
        pages = cache[pdf]
        gold = q["gold_pages"]
        if not isinstance(gold, list) or not gold or 0 in gold:
            todo.append(qid)
            continue
        bad = [g for g in gold if not isinstance(g, int) or isinstance(g, bool) or not 1 <= g <= len(pages)]
        if bad:
            errors.append(f"{qid}: gold page(s) {bad} outside 1..{len(pages)}")
            continue
        if "answer_contains" in q:
            ac = q["answer_contains"]
            if not isinstance(ac, list) or not ac or not all(isinstance(x, str) and x.strip() for x in ac):
                errors.append(f"{qid}: answer_contains must be a non-empty list of strings")
            else:
                gold_text = " ".join(_norm(pages[g - 1]) for g in gold)
                miss = [x for x in ac if _norm(x) not in gold_text]
                if miss:
                    ac_notes.append(f"{qid}: {miss}")

        counts[(q["doc"], q["type"])] += 1
        qw = words(q["question"])
        if qw:
            overlaps.append((qid, max(len(qw & words(pages[g - 1])) / len(qw) for g in gold)))

    print("total valid questions:", sum(counts.values()))
    print("questions per doc/type:", dict(sorted(counts.items())))
    leaky = [f"{i} ({o:.0%})" for i, o in overlaps if o > 0.8]
    if overlaps:
        print(f"avg share of question words found on the gold page: {sum(o for _, o in overlaps) / len(overlaps):.0%}")
    if leaky:
        print("WARNING - question reuses the page's own words (gives BM25 a free win); paraphrase:", ", ".join(leaky))
    if ac_notes:
        print("NOTE - answer_contains not found verbatim in gold-page text layer (fine if only in figure/OCR):", "; ".join(ac_notes))
    if todo:
        print(f"TODO - {len(todo)} question(s) still have placeholder gold_pages [0]:", ", ".join(todo))
    for e in errors:
        print("ERROR", e)
    print("OK" if not (errors or todo) else "NOT READY")
    return 1 if (errors or todo) else 0


if __name__ == "__main__":
    cmd, args = (sys.argv[1] if len(sys.argv) > 1 else ""), sys.argv[2:]
    if cmd == "find" and len(args) >= 2:
        find(args[0], args[1:])
    elif cmd == "show" and len(args) in (2, 3):
        show(args[0], int(args[1]), int(args[2]) if len(args) == 3 else 130)
    elif cmd == "check" and len(args) == 2:
        sys.exit(check(*args))
    else:
        print(__doc__)