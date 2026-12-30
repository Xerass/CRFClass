"""Stage 1 baselines."""
import re

import torch
from sklearn.linear_model import LogisticRegression

from mpt.processing.features import structural_features
from mpt.schema import Block

NUMBERING = re.compile(r"^(chapter\s+)?([ivx]+|[\d.]+)[\s.:)\-]+")


def normalize_heading(text: str) -> str:
    """Lowercase, without numbering or end punctuation."""
    text = " ".join(text.lower().split())
    return NUMBERING.sub("", text).strip(" .:-")


def rule_based_tags(blocks: list[Block], aliases: dict, cfg: dict) -> list[str]:
    """Tag each block with the role of the last detected heading."""
    names = {normalize_heading(n): role for role, a in aliases.items() for n in a["canonical"]}
    role, tags = "Other", []
    for b, f in zip(blocks, structural_features(blocks)):
        looks_like_heading = (f[0] >= cfg["min_size"] or f[2] >= cfg["min_gap"]
                              or f[4] >= cfg["min_uppercase"])
        found = names.get(normalize_heading(b.text)) if looks_like_heading else None
        role = found or role
        tags.append(("B-" if found or not tags else "I-") + role)
    return tags


class BlockClassifier:
    """Logistic regression on each block, no transitions."""

    def __init__(self, C: float = 1.0):
        self.model = LogisticRegression(C=C, max_iter=1000)

    def fit(self, docs: list[tuple[torch.Tensor, torch.Tensor]]) -> "BlockClassifier":
        """Same (x, y) pairs as train_crf."""
        self.model.fit(torch.cat([x for x, _ in docs]).numpy(),
                       torch.cat([y for _, y in docs]).numpy())
        return self

    def decode(self, x: torch.Tensor) -> list[int]:
        """Best tag per block."""
        return self.model.predict(x.numpy()).tolist()
