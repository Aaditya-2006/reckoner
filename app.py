from __future__ import annotations

import json
import os
import shutil
import tempfile
import time

import gradio as gr
import torch

from reckoner.answer import VLM, RateLimiter, decompose
from reckoner.config import SETTINGS as S
from reckoner.encoder import Retriever, gpu
from reckoner.ground import evidence_boxes, overlay, similarity_heatmap
from reckoner.index import PageIndex, merge_hits
from reckoner.library import Library, download_showcase
from reckoner.pdfio import check_pdf, render_pdf

# ----------------------------------------------------------------------------- start-up (runs once)
RETRIEVER = Retriever.load(S.retriever_id)            # at import time: ZeroGPU wants the model on 'cuda' at module level
if not os.path.exists(os.path.join(S.data_dir, "showcase.json")):
    download_showcase(S.showcase_repo, S.data_dir)
SHOWCASE = Library.from_folder(S.data_dir)
VLM_CLIENT = VLM(S.vlm_base_url, S.vlm_api_key, S.vlm_model, S.vlm_reasoning) if S.vlm_api_key else None
LIMITER = RateLimiter(S.vlm_calls_per_hour)
CHUNK = 4 if torch.cuda.is_available() else 1         # pages per GPU call = progress-bar granularity


@gpu(duration=45)
def encode_query(text: str):
    return RETRIEVER.encode_query(text)


@gpu(duration=120)
def encode_pages(images):
    return RETRIEVER.encode_pages(images)


# ----------------------------------------------------------------------------- core logic
def _ip(request: gr.Request | None) -> str:
    if request is None:
        return "local"
    fwd = request.headers.get("x-forwarded-for")
    return (fwd or (request.client.host if request.client else "local")).split(",")[0].strip()


def ask(lib: Library | None, question: str, doc_id: str | None, agentic: bool, use_vlm: bool, request):
    question = (question or "").strip()
    if not question:
        raise gr.Error("Type a question first.")
    if lib is None:
        raise gr.Error("Index a PDF first.")
    vlm_ok = bool(use_vlm and VLM_CLIENT and LIMITER.allow(_ip(request)))
    notes = ["VLM answer skipped (no API key configured, or hourly limit reached) - showing retrieval only."] \
        if use_vlm and not vlm_ok else []

    t0 = time.perf_counter()
    subs = decompose(VLM_CLIENT, question) if (agentic and vlm_ok) else [question]
    t_plan = time.perf_counter() - t0

    t0 = time.perf_counter()
    allowed, per_sub, page_q = lib.doc_mask(doc_id), [], {}
    for s in subs:
        qv = lib.cache.get(s) if lib.cache else None          # pre-computed for the example questions
        if qv is None:
            qv = encode_query(s)
        hits = lib.index.search(qv, k=3 if len(subs) == 1 else 2, allowed=allowed)
        per_sub.append(hits)
        for i, _ in hits:
            page_q.setdefault(i, qv)                           # the sub-query that found the page explains its heatmap
    pages = merge_hits(per_sub, max_pages=3)
    t_retrieve = time.perf_counter() - t0
    best = {}
    for hits in per_sub:
        for i, sc in hits:
            best[i] = max(best.get(i, float("-inf")), sc)

    gallery = []
    for i in pages:
        m, img = lib.index.meta[i], lib.image(i)
        patches, grid = lib.index.patches(i)
        heat = similarity_heatmap(page_q[i], patches, grid)
        gallery.append((overlay(img, heat, evidence_boxes(heat, img.size)),
                        f"{m['doc_title']} - p.{m['page']} - MaxSim {best[i]:.1f}"))

    answer, t_vlm = "", 0.0
    if vlm_ok:
        t0 = time.perf_counter()
        feed = [(f"Page {lib.index.meta[i]['page']} of {lib.index.meta[i]['doc_title']}", lib.image(i))
                for i in pages[: 3 if len(subs) > 1 else 2]]
        try:
            answer = VLM_CLIENT.answer(question, feed)
        except Exception as e:                                 # graceful degradation: retrieval + heatmaps still shown
            notes.append(f"VLM call failed ({type(e).__name__}) - showing retrieval only.")
        t_vlm = time.perf_counter() - t0
    plan = f"agent plan: {' | '.join(subs)}  \n" if len(subs) > 1 else ""
    timing = f"{plan}retrieval {t_retrieve * 1000:.0f} ms" + (f" - planning {t_plan:.1f} s" if agentic else "") + \
             (f" - VLM {t_vlm:.1f} s" if vlm_ok else "")
    return answer or "_No generated answer for this query._", gallery, "  \n".join(notes + [timing])


def ask_showcase(question: str, doc_id: str, agentic: bool, use_vlm: bool, request: gr.Request):
    return ask(SHOWCASE, question, doc_id or None, agentic, use_vlm, request)


def ask_upload(lib, question: str, agentic: bool, use_vlm: bool, request: gr.Request):
    return ask(lib, question, None, agentic, use_vlm, request)


def index_pdf(path: str | None, progress=gr.Progress()):
    if not path:
        raise gr.Error("Choose a PDF first.")
    try:
        n = check_pdf(path, S.max_upload_mb, S.max_upload_pages)
    except ValueError as e:
        raise gr.Error(str(e))
    progress(0, desc="Rendering pages")
    images, labels = render_pdf(path, S.render_dpi, S.max_edge_px)
    tmp, title, meta = tempfile.mkdtemp(prefix="reckoner_"), os.path.basename(path), []
    for i, (img, lab) in enumerate(zip(images, labels), start=1):
        p = os.path.join(tmp, f"{i:04d}.webp")
        img.save(p, "WEBP", quality=85)
        meta.append({"doc_id": "upload", "doc_title": title, "page": i, "label": lab, "image": os.path.basename(p), "path": p})
    embs = []
    for s in range(0, n, CHUNK):
        progress(s / n, desc=f"Encoding pages {s + 1}-{min(s + CHUNK, n)} of {n}")
        embs += encode_pages(images[s:s + CHUNK])
    lib = Library(PageIndex.from_embeddings(embs, meta), [{"id": "upload", "title": title}])
    lib.tmpdir = tmp
    return lib, f"Indexed **{title}** - {n} pages. Ask a question below."


def _cleanup(lib):
    if lib is not None and getattr(lib, "tmpdir", None):
        shutil.rmtree(lib.tmpdir, ignore_errors=True)


def eval_rows():
    p = "eval/results.json"
    if not os.path.exists(p):
        return [], "No results yet - run `python scripts/run_eval.py`."
    r = json.load(open(p))
    rows = [[k, v["recall@1"], v["recall@3"], v["mrr"], v["p50_ms"], v["p95_ms"]] for k, v in r["methods"].items()]
    return rows, f"{r['n']} hand-labelled questions over {r['n_docs']} documents."


# ----------------------------------------------------------------------------- UI
def qa_block():
    q = gr.Textbox(label="Your question", lines=2,
                   placeholder="e.g. Which pin supports complementary PWM and what is the max sink current in Table 14?")
    with gr.Row():
        agentic = gr.Checkbox(label="Agentic mode: split compound questions", value=False)
        use_vlm = gr.Checkbox(label="Write a cited answer with the VLM", value=bool(VLM_CLIENT))
    btn = gr.Button("Ask", variant="primary")
    answer, info = gr.Markdown(), gr.Markdown()
    gallery = gr.Gallery(label="Retrieved pages - heatmap: where late interaction looked, blue box: strongest region",
                         columns=3, height=760, object_fit="contain", preview=True)
    return q, agentic, use_vlm, btn, answer, info, gallery


with gr.Blocks(title="reckoner") as demo:
    gr.Markdown("# reckoner\nAsk questions about dense technical PDFs. Pages are indexed as **images** "
                "(ColQwen2.5 late interaction, no OCR) and every answer shows **where on the page** the evidence is.")
    with gr.Tab("Showcase library"):
        doc = gr.Dropdown([("All documents", "")] + [(d["title"], d["id"]) for d in SHOWCASE.docs], value="", label="Document")
        q, ag, uv, btn, ans, info, gal = qa_block()
        gr.Examples([[e["doc"], e["q"]] for e in getattr(SHOWCASE, "examples", [])], inputs=[doc, q],
                    label="Examples (query embeddings are pre-computed: instant, no GPU quota used)")
        for trigger in (btn.click, q.submit):
            trigger(ask_showcase, [q, doc, ag, uv], [ans, gal, info])
    with gr.Tab("Upload your PDF"):
        gr.Markdown(f"Up to **{S.max_upload_pages} pages / {S.max_upload_mb} MB**. Files are kept only for your session. "
                    "**Privacy:** if the VLM answer is on, the retrieved page images are sent to a third-party API - "
                    "untick it to keep everything on this server.")
        file = gr.File(label="PDF", file_types=[".pdf"], type="filepath")
        index_btn, status = gr.Button("Index my PDF"), gr.Markdown()
        state = gr.State(None, time_to_live=1800, delete_callback=_cleanup)
        uq, uag, uuv, ubtn, uans, uinfo, ugal = qa_block()
        index_btn.click(index_pdf, file, [state, status], concurrency_limit=1)
        for trigger in (ubtn.click, uq.submit):
            trigger(ask_upload, [state, uq, uag, uuv], [uans, ugal, uinfo])
    with gr.Tab("Evaluation"):
        rows, caption = eval_rows()
        gr.Markdown(f"### OCR + text-RAG vs. late-interaction page retrieval\n{caption}")
        gr.Dataframe(value=rows, headers=["Method", "Recall@1", "Recall@3", "MRR", "p50 latency (ms)", "p95 latency (ms)"],
                     interactive=False)
        if os.path.exists("eval/results.png"):
            gr.Image("eval/results.png", interactive=False)
    with gr.Tab("How it works"):
        gr.Markdown(open("HOW_IT_WORKS.md").read() if os.path.exists("HOW_IT_WORKS.md") else "See the README.")

demo.queue(max_size=16, default_concurrency_limit=2)

if __name__ == "__main__":
    demo.launch(theme=gr.themes.Soft())