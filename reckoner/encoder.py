"""ColQwen2.5 / ColQwen2 wrapper: page images -> patch embeddings + grid, text -> query embeddings."""
from __future__ import annotations

import os

import torch
from PIL import Image

from .index import PageEmbedding

try:                       # ZeroGPU shim: a no-op everywhere except on a ZeroGPU Space
    import spaces

    def gpu(duration: int = 60):
        return spaces.GPU(duration=duration)
except ImportError:
    def gpu(duration: int = 60):
        return lambda fn: fn


_DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}


def pick_device_dtype() -> tuple[str, torch.dtype]:
    forced = os.getenv("RETRIEVER_DTYPE")                  # bf16 | fp16 | fp32 - escape hatch if you hit NaNs
    if forced:
        return ("cuda" if torch.cuda.is_available() else "cpu"), _DTYPES[forced]
    if torch.cuda.is_available():
        try:   # bf16 needs compute capability >= 8 (Ampere+); a T4 is 7.5 -> fp16
            return "cuda", torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
        except Exception:
            return "cuda", torch.bfloat16
    return "cpu", torch.bfloat16


class Retriever:
    def __init__(self, model, processor, device: str):
        self.model, self.processor, self.device = model, processor, device

    @classmethod
    def load(cls, model_id: str = "vidore/colqwen2.5-v0.2", device: str | None = None,
             dtype: torch.dtype | None = None) -> "Retriever":
        from colpali_engine.models import ColQwen2, ColQwen2_5, ColQwen2_5_Processor, ColQwen2Processor
        dev, dt = pick_device_dtype()
        device, dtype = device or dev, dtype or dt
        Model, Proc = (ColQwen2_5, ColQwen2_5_Processor) if "colqwen2.5" in model_id.lower() else (ColQwen2, ColQwen2Processor)
        model = Model.from_pretrained(model_id, dtype=dtype).to(device).eval()      # transformers 5: `dtype`, not `torch_dtype`
        return cls(model, Proc.from_pretrained(model_id), device)

    @torch.inference_mode()
    def encode_pages(self, images: list[Image.Image], batch_size: int = 2) -> list[PageEmbedding]:
        out = []
        merge = self.model.spatial_merge_size
        for i in range(0, len(images), batch_size):
            batch = self.processor.process_images(images[i:i + batch_size]).to(self.device)
            emb = self.model(**batch)                                              # (B, L, D), L2-normalised, pad rows zeroed
            keep = batch["attention_mask"].bool()                                  # drops (left) padding
            is_img = self.processor.get_image_mask(batch)                          # True on image-patch tokens
            thw = batch["image_grid_thw"].cpu()                                    # (B, 3): t, h, w in 14px patches (pre-merge)
            for b in range(emb.shape[0]):
                gh, gw = int(thw[b, 1]) // merge, int(thw[b, 2]) // merge
                m = is_img[b][keep[b]]
                assert int(m.sum()) == gh * gw, "patch grid does not match image-token count"
                v = emb[b][keep[b]].float()
                if not torch.isfinite(v).all():
                    raise FloatingPointError("NaN/inf in embeddings - try dtype=torch.float32 or bfloat16")
                out.append(PageEmbedding(v.cpu().half(), m.cpu(), (gh, gw)))
        return out

    @torch.inference_mode()
    def encode_query(self, text: str) -> torch.Tensor:
        batch = self.processor.process_queries(queries=[text]).to(self.device)     # adds 10 augmentation tokens
        emb = self.model(**batch)[0]
        return emb[batch["attention_mask"][0].bool()].float().cpu()                # (n_tokens, D)