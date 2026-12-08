"""Central settings. Every value can be overridden with an environment variable
(on Hugging Face Spaces: Settings -> Variables and secrets)."""
import os
from dataclasses import dataclass


def _env(name: str, default: str) -> str:
    return os.getenv(name, default)


@dataclass(frozen=True)
class Settings:
    # --- retriever ---------------------------------------------------------
    retriever_id: str = _env("RETRIEVER_ID", "vidore/colqwen2.5-v0.2")
    # --- data --------------------------------------------------------------
    showcase_repo: str = _env("SHOWCASE_REPO", "aadi-raj/reckoner-showcase")  # HF *dataset* repo
    data_dir: str = _env("DATA_DIR", "data/showcase")
    # --- answer VLM: any OpenAI-compatible endpoint --------------------------
    vlm_base_url: str = _env("VLM_BASE_URL", "https://generativelanguage.googleapis.com/v1beta/openai/")
    vlm_model: str = _env("VLM_MODEL", "gemini-3.8-flash")
    vlm_api_key: str = _env("VLM_API_KEY", "")
    vlm_reasoning: str = _env("VLM_REASONING_EFFORT", "")          # "low" keeps Gemini 3 thinking-token usage small
    # --- limits ------------------------------------------------------------
    render_dpi: int = int(_env("RENDER_DPI", "170"))
    max_edge_px: int = int(_env("MAX_EDGE_PX", "2200"))
    max_upload_pages: int = int(_env("MAX_UPLOAD_PAGES", "10"))
    max_upload_mb: int = int(_env("MAX_UPLOAD_MB", "25"))
    vlm_calls_per_hour: int = int(_env("VLM_CALLS_PER_HOUR", "20"))


SETTINGS = Settings()