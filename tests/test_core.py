import numpy as np, torch, torch.nn.functional as F
# from reckoner.ground import evidence_boxes, similarity_heatmap   # written in section 7
from reckoner.index import PageEmbedding, PageIndex

D, GH, GW, N, HOT = 32, 8, 6, 12, 7
g = torch.Generator().manual_seed(0)
unit = lambda *s: F.normalize(torch.randn(*s, generator=g), dim=-1)
QW = unit(4, D)                          # 4 "word" query tokens
Q = torch.cat([QW, unit(10, D)])         # + 10 augmentation tokens, like the real model


def page(plant):
    patches = unit(GH * GW, D)
    if plant:                            # a 2x2 block of patches (rows 2-3, cols 3-4) resembles the query words
        for t in range(4):
            patches[(2 + t // 2) * GW + 3 + t % 2] = F.normalize(QW[t] + 0.15 * torch.randn(D, generator=g), dim=-1)
    vecs = torch.cat([patches, unit(6, D)])
    mask = torch.cat([torch.ones(GH * GW, dtype=torch.bool), torch.zeros(6, dtype=torch.bool)])
    return PageEmbedding(vecs.half(), mask, (GH, GW))


idx = PageIndex.from_embeddings([page(i == HOT) for i in range(N)], [{"page": i + 1} for i in range(N)])


def test_search():
    for mode in ("full", "two_stage"):
        assert idx.search(Q, k=3, mode=mode)[0][0] == HOT


# def test_heatmap_and_box():
#     patches, grid = idx.patches(HOT)
#     heat = similarity_heatmap(Q, patches, grid)
#     r, c = np.unravel_index(heat.argmax(), heat.shape)
#     assert 2 <= r <= 3 and 3 <= c <= 4
#     (x0, y0, x1, y1), _ = evidence_boxes(heat, (600, 800))[0]
#     assert 3 <= (x0 + x1) / 2 / 600 * GW <= 5.5 and 2 <= (y0 + y1) / 2 / 800 * GH <= 4.5