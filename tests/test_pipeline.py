import importlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import gradio as gr
import pymupdf

from fakes import FakeRetriever


def make_pdf(path, words, pages=3):
    doc = pymupdf.open()
    for i in range(pages):
        doc.new_page(width=595, height=842).insert_text((72, 100), f"{words} page {i + 1} " + "lorem ipsum " * (i + 3))
    doc.save(str(path))


class StubVLM:
    def __init__(self):
        self.calls = []

    def answer(self, question, pages):
        self.calls.append((question, [label for label, _ in pages]))
        return "**Answer** 25 mA [p.2]"

    def text(self, system, user, max_tokens=400):
        return '["first sub question", "second sub question"]'


def test_build_showcase_and_app_end_to_end(tmp_path, monkeypatch):
    from scripts.build_index import build_showcase
    from reckoner.library import Library

    for name in ("alpha", "beta"):
        make_pdf(tmp_path / f"{name}.pdf", name)
    manifest = {"docs": [{"id": n, "title": n.title(), "pdf": str(tmp_path / f"{n}.pdf"), "url": ""} for n in ("alpha", "beta")],
                "examples": [{"doc": "alpha", "q": "what is alpha?"}]}
    out = tmp_path / "showcase"
    build_showcase(manifest, str(out), FakeRetriever())
    assert json.load(open(out / "showcase.json"))["docs"][0]["n_pages"] == 3
    lib = Library.from_folder(str(out))
    assert lib.index.n_pages == 6 and lib.cache.get("what is alpha?") is not None and lib.image(0).size[0] > 100

    # ---- import the Gradio app against that data, with the fake retriever and a stub VLM
    monkeypatch.setenv("DATA_DIR", str(out))
    monkeypatch.setenv("VLM_API_KEY", "test-key")
    import reckoner.config
    importlib.reload(reckoner.config)
    monkeypatch.setattr("reckoner.encoder.Retriever.load", classmethod(lambda cls, *a, **k: FakeRetriever()))
    sys.modules.pop("app", None)
    app = importlib.import_module("app")
    assert isinstance(app.demo, gr.Blocks)
    stub = StubVLM()
    monkeypatch.setattr(app, "VLM_CLIENT", stub)

    # showcase, cached example query, VLM on
    ans, gallery, info = app.ask_showcase("what is alpha?", "alpha", False, True, None)
    assert len(gallery) == 3 and "25 mA" in ans and "retrieval" in info
    assert stub.calls[-1][1][0].startswith("Page ") and len(stub.calls[-1][1]) == 2      # top-2 pages go to the VLM
    # free-form query (goes through the encoder), all documents, no VLM
    ans, gallery, info = app.ask_showcase("completely new question about pins", "", False, False, None)
    assert len(gallery) == 3 and ans.startswith("_No generated")
    # agentic mode: 2 sub-queries -> up to 3 merged pages and up to 3 pages to the VLM
    ans, gallery, info = app.ask_showcase("compound question", "beta", True, True, None)
    assert 2 <= len(gallery) <= 3 and "agent plan" in info

    # upload sandbox
    lib2, status = app.index_pdf(str(tmp_path / "alpha.pdf"), progress=lambda *a, **k: None)
    assert lib2.index.n_pages == 3 and "Indexed" in status
    ans, gallery, info = app.ask_upload(lib2, "what is on page two?", False, False, None)
    assert len(gallery) == 3
    app._cleanup(lib2)
    assert not Path(lib2.tmpdir).exists()