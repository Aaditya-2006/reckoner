"""PDF -> page images (no OCR). Page numbers everywhere are 1-based PDF indices."""
import pymupdf
from PIL import Image


def check_pdf(path: str, max_mb: int, max_pages: int) -> int:
    """Return the page count or raise ValueError with a user-friendly message."""
    import os
    if os.path.getsize(path) > max_mb * 1024 * 1024:
        raise ValueError(f"File is larger than {max_mb} MB.")
    try:
        doc = pymupdf.open(path)
    except Exception as e:                                # corrupt / not a PDF
        raise ValueError(f"Could not open this file as a PDF ({e}).") from e
    if doc.needs_pass:
        raise ValueError("Password protected PDFs are not supported.")
    n = doc.page_count
    doc.close()
    if n > max_pages:
        raise ValueError(f"This PDF has {n} pages; accepting only up to {max_pages}.")
    return n


def render_pdf(path: str, dpi: int = 170, max_edge: int = 2200, max_pages: int | None = None):
    """Render each page to an RGB PIL image. Returns (images, printed_labels)."""
    doc = pymupdf.open(path)
    n = doc.page_count if max_pages is None else min(doc.page_count, max_pages)
    images, labels = [], []
    for i in range(n):
        page = doc[i]
        zoom = min(dpi / 72.0, max_edge / max(page.rect.width, page.rect.height))
        pix = page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), alpha=False)
        images.append(Image.frombytes("RGB", (pix.width, pix.height), pix.samples))
        labels.append(page.get_label() or str(i + 1))      # printed page label if the PDF has one
    doc.close()
    return images, labels


def page_texts(path: str) -> list[str]:
    """Native text layer per page (used only by the text-RAG baselines in the eval)."""
    doc = pymupdf.open(path)
    out = [p.get_text("text") for p in doc]
    doc.close()
    return out