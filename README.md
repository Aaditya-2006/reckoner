# Reckoner
 
**Ask a datasheet, schematic or research paper a question, and see exactly where on the page the answer is.**
 
Reckoner is a patch-level multimodal RAG system for dense technical PDFs. Instead of running OCR and chunking text, it indexes every page as an *image*, retrieves with late interaction (ColQwen2.5, in the ColPali family), draws a similarity heatmap on the winning pages, and has a vision-language model write a cited answer.
 
**[Live demo on Hugging Face Spaces](https://huggingface.co/spaces/aadi-raj/reckoner)**
 
![Heatmap on page 8 of "Attention Is All You Need"](docs/attn_htmp.jpeg)
 
*Query: "What BLEU score does the big Transformer get on English-to-German?" The heat sits on the Table 2 caption, the BLEU columns and the Transformer (big) row; the blue boxes mark the strongest regions.*
 
## Why
 
Most "chat with your PDF" tools extract text, split it into chunks and embed those. That works for prose and falls apart on the things engineers actually ask about: register tables, pinouts, timing diagrams, block diagrams and schematics. Reckoner keeps the page as a picture, so the layout survives, and it shows its evidence so you can check the answer at a glance.
 
## Features
 
- **OCR-free retrieval.** Each page becomes about 700 to 800 patch vectors (128-d) from ColQwen2.5. A page's score is MaxSim: every query token takes its best-matching patch, and the maxima are summed.
- **Two-stage search.** A cheap first stage over row- and column-pooled patch grids shortlists 20 pages; exact MaxSim then ranks them.
- **Visual grounding.** Token-by-patch similarities become a heatmap and evidence boxes drawn on the page image. Blank-paper patches are masked out.
- **Cited answers.** The top pages go to an OpenAI-compatible vision model that must cite `[p.N]`, quote values with their conditions, and say "not found" instead of guessing.
- **Agentic mode.** Compound questions ("which pin does X and what is the limit in Table 14?") are split into sub-queries, retrieved separately and merged.
- **Upload sandbox.** Drop in your own PDF (up to 10 pages) and query it after live indexing.
- **Evaluation tab.** Text-RAG baselines versus late interaction on a hand-labelled question set.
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
           -> top 2 pages + question -> VLM -> cited answer
```
 
## Results
 
Page-level retrieval on **N hand-labelled diagram/table-heavy questions** over **M documents** (hardware: *fill in*). Recall@k counts a hit if any gold page is in the top k. Intervals are 95% Wilson intervals on Recall@1.
 
| Method | Recall@1 | Recall@3 | MRR | p50 latency |
|---|---|---|---|---|
| BM25 (native text layer) | TBD | TBD | TBD | TBD |
| BM25 (Tesseract OCR) | TBD | TBD | TBD | TBD |
| Dense text (bge-small) | TBD | TBD | TBD | TBD |
| Reckoner: 1 vector per page | TBD | TBD | TBD | TBD |
| Reckoner: MaxSim (full) | TBD | TBD | TBD | TBD |
| Reckoner: two-stage | TBD | TBD | TBD | TBD |
 
> Fill this table from `eval/results.json` after running `scripts/run_eval.py`. Report losses as well as wins, and give the per-type breakdown (table, figure, text, compound).
 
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
scripts/                build_index.py, run_eval.py, check_vlm.py
tests/                  unit tests and a weight-free end-to-end test
eval/                   questions, results.json, results.png
```
 
## Tests
 
```bash
python -m pytest -q
```
 
The suite runs without a GPU or model weights. A stand-in retriever exercises indexing, search, heatmaps, agent mode, the upload flow and the Gradio app logic. It does not measure retrieval quality; that is what the evaluation is for.
 
## Limitations
 
- The heatmap shows where the query words matched (captions, headers, labels), not proof of the exact table cell. The patch grid is coarse, so boxes cover regions, not single numbers.
- Retrieval sees each page at roughly 768 visual tokens, so very small print can be missed.
- Retrieval is page-level, and dense visual retrievers are weaker than BM25 on exact identifiers such as part numbers.
- The answer model can still misread a value. Always check the highlighted page.
- Free-tier model APIs and GPU quotas are rate-limited and change over time.
 
## Privacy
 
Uploaded PDFs are rendered in a per-session temporary folder that is deleted when the session ends. If the "write a cited answer" option is on, the retrieved page images are sent to the configured third-party VLM API; untick it to keep everything on the server. Some free API tiers may use prompts to improve their products, so avoid uploading confidential documents.
 
## Credits and licenses
 
- ColPali: Faysse et al., *ColPali: Efficient Document Retrieval with Vision Language Models* (2024), and the [colpali-engine](https://github.com/illuin-tech/colpali) library.
- Retriever: [`vidore/colqwen2.5-v0.2`](https://huggingface.co/vidore/colqwen2.5-v0.2). Read the model card: at the time of writing the adapter is MIT, while the Qwen2.5-VL-3B backbone is under Qwen's research license.
- Showcase documents are the property of their authors and vendors; they are not redistributed here. Source links are in `showcase.json`.
- Code license: add a `LICENSE` file to this repository (MIT is a common choice).
 
