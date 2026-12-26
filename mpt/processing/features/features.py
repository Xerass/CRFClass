"""Reads block features for the CRF: structural features + MiniLM embeddings"""

from collections import Counter
import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from mpt.schema import Block

def __body_height(blocks: list[Block]) -> float:
    """reads most common font height"""
    counts = Counter()
    for b in blocks:
        counts[round(b.font_height * 2) / 2] += len(b.text)
    return counts.most_common(1)[0][0] or 1.0

def structural_features(blocks: list[Block]) -> np.ndarray:
    """[n, 6]: relative size, center offset, relative gap, relative length, uppercase
    fraction, relative position. Size and gap are normalized within native / OCR blocks."""
    body, gap = {}, {}
    for ocr in {b.is_ocr for b in blocks}:
        same = [b for b in blocks if b.is_ocr == ocr]
        body[ocr] = _body_height(same)
        gap[ocr] = float(np.median([b.line_spacing_above for b in same])) or 1.0
    length = float(np.median([b.n_tokens for b in blocks])) or 1.0

    rows = []
    for i, b in enumerate(blocks):
        letters = [c for c in b.text if c.isalpha()]
        center = (b.bbox[0] + b.bbox[2]) / 2
        rows.append([b.font_height / body[b.is_ocr],
                     abs(center - b.page_width / 2) / b.page_width,
                     b.line_spacing_above / gap[b.is_ocr],
                     b.n_tokens / length,
                     sum(c.isupper() for c in letters) / len(letters) if letters else 0.0,
                     i / len(blocks)])
    return np.array(rows, dtype=np.float32)

def fit_scaler(train_docs: list[list[Block]]) -> StandardScaler:
    """Fit on training-fold documents only."""
    return StandardScaler().fit(np.vstack([structural_features(b) for b in train_docs]))


def block_features(blocks: list[Block], embedder, scaler: StandardScaler) -> torch.Tensor:
    """z_i = [MiniLM(block_i) ; standardized structural_i]. embedder = SentenceTransformer(name)."""
    emb = embedder.encode([b.text for b in blocks], show_progress_bar=False)
    struct = scaler.transform(structural_features(blocks))
    return torch.tensor(np.hstack([emb, struct]), dtype=torch.float32)