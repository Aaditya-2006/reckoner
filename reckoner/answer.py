"""Answer synthesis with any OpenAI-compatible vision LLM + small agent helpers."""
from __future__ import annotations

import base64
import io
import json
import re
import time
from collections import defaultdict, deque

from openai import OpenAI
from PIL import Image

SYSTEM = """You are reckoner, a careful assistant for technical documents (datasheets, schematics, papers).
You receive the user's question and one or more page images retrieved from the document(s).
Rules:
1. Use ONLY what is visible on the provided pages. Never fill gaps from memory.
2. Cite every claim as [p.N] using the page numbers in the labels, adding the table/figure label when visible, e.g. [p.87, Table 14].
3. Quote numbers and units exactly as printed and state the conditions that go with them (temperature, VDD, package, pin).
4. If the pages do not contain the answer, reply "Not found in the retrieved pages." and say what the pages do show.
Format: **Answer** (1-3 sentences) / **Evidence** (bullets with citations) / **Reasoning** (short numbered steps)."""

DECOMPOSE = """Split the user's question into at most 3 independent, self-contained search queries for finding
pages in a technical document. Return ONLY a JSON list of strings. If the question is already a single
information need, return a list containing just the original question."""


def to_data_uri(img: Image.Image, max_edge: int = 1800, quality: int = 85) -> str:
    img = img.convert("RGB")
    img.thumbnail((max_edge, max_edge))
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def build_messages(question: str, pages: list[tuple[str, Image.Image]]) -> list[dict]:
    """pages: [(label, PIL image)] - the label is what the model will cite, e.g. 'Page 87 of STM32F103 datasheet'."""
    content = [{"type": "text", "text": f"Question: {question}\n\n{len(pages)} retrieved page image(s) follow."}]
    for label, img in pages:
        content.append({"type": "text", "text": f"--- {label} ---"})
        content.append({"type": "image_url", "image_url": {"url": to_data_uri(img)}})
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": content}]


def cited_pages(text: str) -> list[int]:
    """Page numbers the model cited, e.g. '[p.87, Table 14]' -> [87]."""
    return sorted({int(n) for n in re.findall(r"\[\s*p\.?\s*(\d+)", text, flags=re.I)})


class VLM:
    def __init__(self, base_url: str, api_key: str, model: str, reasoning_effort: str = ""):
        self.model = model
        self.extra = {"reasoning_effort": reasoning_effort} if reasoning_effort else {}   # e.g. "low" for Gemini
        self.client = OpenAI(base_url=base_url, api_key=api_key or "missing", timeout=90, max_retries=2)

    def answer(self, question: str, pages: list[tuple[str, Image.Image]], max_tokens: int = 3000) -> str:
        r = self.client.chat.completions.create(model=self.model, max_tokens=max_tokens,
                                                messages=build_messages(question, pages), **self.extra)
        return (r.choices[0].message.content or "").strip()

    def text(self, system: str, user: str, max_tokens: int = 1000) -> str:
        r = self.client.chat.completions.create(model=self.model, max_tokens=max_tokens, **self.extra,
                                                messages=[{"role": "system", "content": system},
                                                          {"role": "user", "content": user}])
        return (r.choices[0].message.content or "").strip()


def decompose(vlm: VLM, question: str) -> list[str]:
    """Agentic step: split a compound question into <=3 sub-queries. Falls back to the original question."""
    try:
        raw = vlm.text(DECOMPOSE, question)
        subs = [s.strip() for s in json.loads(re.search(r"\[.*\]", raw, re.S).group(0)) if isinstance(s, str) and s.strip()]
        return subs[:3] or [question]
    except Exception:
        return [question]


class RateLimiter:
    """Sliding-window limiter: at most `per_hour` calls per key (e.g. client IP)."""
    def __init__(self, per_hour: int):
        self.per_hour, self.hits = per_hour, defaultdict(deque)

    def allow(self, key: str) -> bool:
        now, q = time.time(), self.hits[key]
        while q and now - q[0] > 3600:
            q.popleft()
        if len(q) >= self.per_hour:
            return False
        q.append(now)
        return True