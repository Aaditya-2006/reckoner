# Reckoner
 
**Ask a datasheet, schematic or research paper a question, and see exactly where on the page the answer is.**
 
Reckoner is a patch-level multimodal RAG system for dense technical PDFs. Instead of running OCR and chunking text, it indexes every page as an *image*, retrieves with late interaction (ColQwen2.5, in the ColPali family), draws a similarity heatmap on the winning pages, and has a vision-language model write a cited answer.
 
**[Live demo on Hugging Face Spaces](https://huggingface.co/spaces/aadi-raj/reckoner)**
 
![Heatmap on page 8 of "Attention Is All You Need"](docs/attn_htmp.jpeg)
 
*Query: "What BLEU score does the big Transformer get on English-to-German?" The heat sits on the Table 2 caption, the BLEU columns and the Transformer (big) row; the blue boxes mark the strongest regions.*
 
## Results at a glance
 
Measured on 37 questions over 2 documents (an ML paper and an MCU datasheet summary):
 
- ColQwen2.5 MaxSim ranked the right page first for **81.1%** of questions, versus **48.6%** for BM25 on the PDF text layer and **54.1%** for BM25 on Tesseract OCR.
- A dense text-embedding baseline (bge-small) reached **73.0%**. The gap to Reckoner is **not statistically meaningful** at this sample size (30 vs 27 of 37 questions).
- The cheap two-stage search matched exact MaxSim at Recall@1 with a shortlist of 5 of 41 pages.
- End to end, **13 of 15** answers contained the key facts, and the two misses were refusals ("not found"), not wrong values.
 
Details, error bars and caveats are in [Results](#results).
 
## Why
 
Most "chat with your PDF" tools extract text, split it into chunks and embed those. That works for prose and tends to struggle with what engineers actually ask about: register tables, pinouts, timing diagrams, block diagrams and schematics. In the evaluation below, BM25 on the text layer ranked the right page first for only 3 of 11 figure questions. Reckoner keeps the page as a picture, so the layout survives, and it shows its evidence so you can check the answer at a glance.
 
## Features
 
- **OCR-free retrieval.** Each page becomes about 700 to 800 patch vectors (128-d) from ColQwen2.5. A page's score is MaxSim: every query token takes its best-matching patch, and the maxima are summed.
- **Two-stage search.** A cheap first stage over row- and column-pooled patch grids shortlists 20 pages; exact MaxSim then ranks them. In the evaluation it matched exact MaxSim at Recall@1 down to a shortlist of 5.
- **Visual grounding.** Token-by-patch similarities become a heatmap and evidence boxes drawn on the page image. Blank-paper patches are masked out.
- **Cited answers.** The top pages go to an OpenAI-compatible vision model that must cite `[p.N]`, quote values with their conditions, and say "not found" instead of guessing.
- **Agentic mode.** Compound questions ("which pin does X and what is the limit in Table 14?") are split into sub-queries, retrieved separately and merged.
- **Upload sandbox.** Drop in your own PDF (up to 10 pages) and query it after live indexing.
- **Evaluation tab.** Text-RAG baselines versus late interaction on a labelled question set.
- **Safe by default.** Per-session state with cleanup, size and page limits, and a per-IP rate limit on the VLM.
 
## How it works
 
```
OFFLINE (GPU, once per document)
  PDF -> PyMuPDF -> page images -> ColQwen2.5 -> patch vectors per page
                                                   |
        index.safetensors + meta.json + pages/*.webp -> Hugging Face dataset repo
 
ONLINE (Gradio app)
  question -> ColQwen2.5 text side -> one vector per query token
           -> stage 1: MaxSim over pooled patches   -> 20 candidate pages
           -> stage 2: exact MaxSim                 -> top 3 pages
           -> token x patch similarity -> heatmap + boxes on the page
           -> top pages + question -> VLM -> cited answer
```
 
## Results
 
**Setup.** 37 questions over 2 documents: "Attention Is All You Need" (15 pages) and the ATmega48PA/88PA/168PA/328P datasheet summary (26 pages), 41 pages in total. The questions split into 12 table, 11 figure and 14 text questions. Retrieval is scored at page level: a hit means any gold page is in the top k. Intervals are 95% Wilson intervals on Recall@1. Latency is per query on one GPU (**fill in the GPU model**) and includes query encoding for the dense and Reckoner rows; BM25's "<1 ms" means under a millisecond.
 
| Method | Recall@1 (95% CI) | Recall@3 | MRR | p50 latency |
|---|---|---|---|---|
| BM25, native text layer | 48.6% (33.4-64.1) | 81.1% | 0.655 | <1 ms |
| BM25, Tesseract OCR | 54.1% (38.4-69.0) | 75.7% | 0.663 | <1 ms |
| Dense text (bge-small) | 73.0% (57.0-84.6) | 86.5% | 0.818 | 11 ms |
| Reckoner, 1 vector per page | 64.9% (48.8-78.2) | 83.8% | 0.766 | 94 ms |
| **Reckoner, MaxSim (full)** | **81.1% (65.8-90.5)** | **91.9%** | **0.880** | 126 ms |
| Reckoner, two-stage | 81.1% (65.8-90.5) | 91.9% | 0.878 | 98 ms |
 
![Recall by method](eval/results.png)
 
**Recall@1 by question type** (correct / total):
 
| Method | Figure (11) | Table (12) | Text (14) |
|---|---|---|---|
| BM25, native text layer | 3 | 5 | 10 |
| BM25, Tesseract OCR | 4 | 6 | 10 |
| Dense text (bge-small) | 7 | 10 | 10 |
| Reckoner, 1 vector per page | 6 | 9 | 9 |
| Reckoner, MaxSim (full) | 7 | 9 | 14 |
| Reckoner, two-stage | 7 | 9 | 14 |
 
**Two-stage shortlist size** (same questions, so descriptive only):
 
| Shortlist K | Recall@1 | Recall@3 | p50 latency |
|---|---|---|---|
| 3 | 78.4% | 91.9% | 101 ms |
| 5 | 81.1% | 94.6% | 129 ms |
| 10 | 81.1% | 91.9% | 107 ms |
| 20 (default) | 81.1% | 91.9% | 105 ms |
| exact MaxSim | 81.1% | 91.9% | 126 ms |
 
**End to end** (15 questions with checkable key facts, top-2 pages sent to the VLM): 13 answers contained the key facts, the gold page was in the top 3 for 14 questions, and there were no API errors. One refusal came from a retrieval miss (the register-summary pages look alike). The other came from evidence ranked third that never reached the VLM. Median time per answer was 46.7 s, dominated by the VLM call; retrieval is about 0.1 s.
 
**How to read this**
 
- Reckoner clearly beats BM25 on the text layer (intervals do not overlap) and is ahead of BM25 on OCR, although that gap's intervals touch at the edges.
- Against dense text embeddings the difference is within noise: one question is 2.7 points, and the intervals overlap heavily. On figures the two tie (7 of 11); on tables dense text is slightly ahead (10 vs 9 of 12). The visual retriever's clearest advantage here is on text questions, where it got 14 of 14 right at rank 1.
- Multi-vector scoring beat a single mean vector (30 vs 24 of 37 correct), which supports the design but is not a controlled test.
- At 41 pages the two-stage search saves no time, because the roughly 95 ms query encoder dominates latency. Its purpose is scale.
- **Limits of this evaluation:** a small question set over two documents, written by one person with LLM assistance and checked against the PDFs' text layers; both PDFs have clean text layers, the best case for the text baselines, and scanned documents were not tested; the shortlist sweep reuses the same questions; compound questions are only covered by the end-to-end check.
 
**Reproduce**
 
```bash
python scripts/label_tools.py check eval/questions.jsonl pdfs
python scripts/run_eval.py --questions eval/questions.jsonl --pdf-dir pdfs --showcase data/showcase --out eval
python scripts/e2e_eval.py --n 15       # needs VLM_API_KEY and a fresh process
```
 
## Quickstart
 
### 1. Install
 
```bash
git clone https://github.com/Aaditya-2006/reckoner.git
cd reckoner
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt gradio pytest
```
 
### 2. Build an index (needs a GPU; Kaggle or Colab works)
 
Put your PDFs in `pdfs/` and list them in `showcase.json` with a few example questions, then:
 
```bash
python scripts/build_index.py --manifest showcase.json --out data/showcase
```
 
Push `data/showcase` to a (private) Hugging Face dataset repo, and set `SHOWCASE_REPO` to its name.
 
### 3. Run the app
 
```bash
export HF_TOKEN=hf_...            # read token, only if the dataset is private
export VLM_API_KEY=...            # any OpenAI-compatible vision endpoint
export VLM_REASONING_EFFORT=low   # for Gemini models
export SHOWCASE_REPO=your-user/your-showcase-dataset
python app.py
```
 
The first start downloads about 8 GB of model weights. Free-form questions need a GPU to be fast; example questions use pre-computed embeddings and are instant on any machine.
 
### 4. Deploy on Hugging Face Spaces
 
Create a Gradio Space, add the secrets below, and push this repository's files to it. The header at the top of this README is the Space's configuration. Do not commit your source PDFs.
 
## Configuration
 
All settings are environment variables (Space secrets and variables in production).
 
| Variable | Purpose | Default |
|---|---|---|
| `RETRIEVER_ID` | Retriever model | `vidore/colqwen2.5-v0.2` |
| `SHOWCASE_REPO` | HF dataset repo with the built index | none |
| `HF_TOKEN` | Read token for a private dataset | none |
| `VLM_API_KEY` | Key for the answer model (unset = retrieval only) | none |
| `VLM_BASE_URL` | OpenAI-compatible endpoint | Gemini endpoint |
| `VLM_MODEL` | Vision model name | see `reckoner/config.py` |
| `VLM_REASONING_EFFORT` | e.g. `low` for thinking models | empty |
| `VLM_CALLS_PER_HOUR` | Per-IP limit; `0` disables the VLM | `20` |
| `MAX_UPLOAD_PAGES` / `MAX_UPLOAD_MB` | Upload limits | `10` / `25` |
| `RETRIEVER_DTYPE` | `bf16`, `fp16` or `fp32` override | auto |
 
## Project layout
 
```
app.py                  Gradio app (Space entrypoint)
reckoner/
  config.py             settings from environment variables
  pdfio.py              PDF -> page images
  encoder.py            ColQwen wrapper: pages and queries -> vectors + patch grid
  index.py              multi-vector index, MaxSim, two-stage search
  ground.py             heatmap, evidence boxes, overlay
  answer.py             VLM client, prompts, query decomposition, rate limiter
  library.py            showcase loading and query cache
scripts/                build_index.py, run_eval.py, e2e_eval.py, label_tools.py, check_vlm.py
tests/                  unit tests and a weight-free end-to-end test
eval/                   questions.jsonl, results.json, results.png, e2e.json
```
 
## Tests
 
```bash
python -m pytest -q
```
 
The suite runs without a GPU or model weights. A stand-in retriever exercises indexing, search, heatmaps, agent mode, the upload flow and the Gradio app logic. It does not measure retrieval quality; that is what the evaluation is for.
 
## Limitations
 
- The heatmap shows where the query words matched (captions, headers, labels), not proof of the exact table cell. The patch grid is coarse, so boxes cover regions, not single numbers.
- Retrieval sees each page at roughly 768 visual tokens, so very small print can be missed.
- Retrieval is page-level. Pages that look alike (for example consecutive register tables) can be confused, as in one end-to-end miss. Dense visual retrievers are also weaker than BM25 on exact identifiers such as part numbers.
- The answer model can still misread a value, and full answers take tens of seconds with the current thinking model. Always check the highlighted page.
- The evaluation is small (37 questions, 2 documents); see the caveats above before quoting any number.
- Free-tier model APIs and GPU quotas are rate-limited and change over time.
 
