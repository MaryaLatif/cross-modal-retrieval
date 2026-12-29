from __future__ import annotations

import numpy as np


def _ranks_from_similarity(sim: np.ndarray, positive_mask: np.ndarray) -> np.ndarray:
    """Return 1-based rank of the best positive for each query (rows)."""
    order = np.argsort(-sim, axis=1)
    ranks = np.empty(sim.shape[0], dtype=np.int32)
    for i, row in enumerate(order):
        hits = np.flatnonzero(positive_mask[i, row])
        ranks[i] = int(hits[0]) + 1 if len(hits) else sim.shape[1]
    return ranks


def retrieval_metrics(image_emb: np.ndarray, text_emb: np.ndarray, captions_per_image: int = 5) -> dict:
    """Compute bidirectional retrieval metrics.

    image_emb: (N, D) L2-normalized
    text_emb:  (N * captions_per_image, D) L2-normalized, grouped by image
    """
    sim_i2t = image_emb @ text_emb.T
    n_img, n_txt = sim_i2t.shape
    pos_i2t = np.zeros((n_img, n_txt), dtype=bool)
    pos_t2i = np.zeros((n_txt, n_img), dtype=bool)
    for i in range(n_img):
        start = i * captions_per_image
        end = start + captions_per_image
        pos_i2t[i, start:end] = True
        pos_t2i[start:end, i] = True

    ranks_i2t = _ranks_from_similarity(sim_i2t, pos_i2t)
    ranks_t2i = _ranks_from_similarity(sim_i2t.T, pos_t2i)

    def pack(ranks: np.ndarray) -> dict[str, float]:
        return {
            "R@1": float(np.mean(ranks <= 1) * 100),
            "R@5": float(np.mean(ranks <= 5) * 100),
            "R@10": float(np.mean(ranks <= 10) * 100),
            "MRR": float(np.mean(1.0 / ranks)),
            "MedR": float(np.median(ranks)),
        }

    i2t = pack(ranks_i2t)
    t2i = pack(ranks_t2i)
    rsum = i2t["R@1"] + i2t["R@5"] + i2t["R@10"] + t2i["R@1"] + t2i["R@5"] + t2i["R@10"]
    return {"i2t": i2t, "t2i": t2i, "rsum": float(rsum)}
