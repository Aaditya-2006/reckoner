"""Sanity-check VLM_API_KEY / VLM_MODEL / VLM_BASE_URL with a tiny synthetic page before you deploy."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from PIL import Image, ImageDraw, ImageFont

from reckoner.answer import VLM
from reckoner.config import SETTINGS as S

img = Image.new("RGB", (900, 200), "white")
ImageDraw.Draw(img).text((30, 70), "Table 14: IOH max = 25 mA", fill="black", font=ImageFont.load_default(size=44))
print(VLM(S.vlm_base_url, S.vlm_api_key, S.vlm_model, S.vlm_reasoning).answer(
    "What is the maximum IOH?", [("Page 14 of test document", img)]))