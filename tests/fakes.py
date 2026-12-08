"""A weight-free stand-in for the ColQwen retriever so the whole pipeline can be tested on a laptop / in CI."""
import zlib

import torch
import torch.nn.functional as F

from reckoner.index import PageEmbedding

D, GRID = 128, (8, 6)


def _unit(n, seed):
    g = torch.Generator().manual_seed(seed)
    return F.normalize(torch.randn(n, D, generator=g), dim=-1)


class FakeRetriever:
    def encode_pages(self, images, batch_size=2):
        out = []
        for img in images:
            seed = zlib.crc32(img.tobytes()[:4096]) % (2 ** 31)
            vecs = torch.cat([_unit(GRID[0] * GRID[1], seed), _unit(6, seed + 1)])
            mask = torch.cat([torch.ones(GRID[0] * GRID[1], dtype=torch.bool), torch.zeros(6, dtype=torch.bool)])
            out.append(PageEmbedding(vecs.half(), mask, GRID))
        return out

    def encode_query(self, text):
        return _unit(len(text.split()) + 10, zlib.crc32(text.encode()) % (2 ** 31))