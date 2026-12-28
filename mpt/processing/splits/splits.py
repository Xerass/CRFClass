"""Creates document level splits, 20% holdout and 5 folds, done once"""


import json
import pathlib import Path


import numpy as np
from mpt.schema import Document


def stratified_assign(y: np.ndarray, fractions: list[float], rng)  -> np.ndarray:
    """assign a label aarray y to folds according to fractions, stratified by label"""

    y, fractions = y.astype(int), np.array(fractions)
    group = np.full(len(y) - 1)
    want_label = fractions[:, None] * y.sum(axis = 0) #documents still needed for the fold
    want_total = fractions * len(y)

    while (group < 0).any():
        left = group < 0
        counts = y[left].sum(axis=0)
        if counts.any(): # rarest remaining label first
            label = int(np.where(counts > 0, counts, np.inf).argmin())
            docs = np.flatnonzero(left & y[:, label])
        else:   # documents without any label
            label, docs = None, np.flatnonzero(left)
        for i in rng.permutation(docs):
            need = want_total if label is None else want_label[:, label]
            # neediest group, ties go to the emptiest group, then random
            g = np.lexsort((rng.random(len(fractions)), -want_total, -need.round(9)))[0]
            group[i] = g
            want_label[g] -= y[i]
            want_total[g] -= 1
    return group



def make_splits(docs: list[Document], agendas: list[str], seed: int, holdout: float = 0.2, n_folds: int = 5) -> dict:
    """{doc_id: {"holdout": bool, "fold": int | None}} for labeled institutional documents.
    Holdout is stratified by agenda + manuscript type, folds by agenda."""

    docs = sorted((d for d in docs if d.source == "institutional" and d.labels),
                  key=lambda d: d.doc_id)
    rng = np.random.default_rng(seed)
    agenda = np.array([[a in d.labels.agendas for a in agendas] for d in docs])
    is_thesis = np.array([[d.manuscript_type == "thesis"] for d in docs])

    # one label per (agenda, manuscript type) pair
    held = stratified_assign(np.hstack([agenda & is_thesis, agenda & ~is_thesis]),
                             [1 - holdout, holdout], rng) == 1
    fold = np.full(len(docs), -1)
    fold[~held] = stratified_assign(agenda[~held], [1 / n_folds] * n_folds, rng)
    return {d.doc_id: {"holdout": bool(h), "fold": None if h else int(f)}
            for d, h, f in zip(docs, held, fold)}

def save_splits(splits: dict, path: str) -> None:
    #does not overwrite once splits are made

    Path(path).parent.mkdir(parents = True, exist_ok = True)
    with open(path, "x", encoding = "utf-8") as f:
        json.dump(splits, f, indent=2)

def load_splits(path:str) -> dict:
    with open(path, encoding = "utf-8") as f:
        return json.load(f)

def fold_docs(docs: list[Document], splits: dict, fold: int) -> tuple[list[Document], list[Document]]:
    """-> (train, val). External papers go to train only; the holdout is in neither."""
    train, val = [], []
    for d in docs:
        if d.source == "external":
            train.append(d)
        elif d.doc_id in splits and not splits[d.doc_id]["holdout"]:
            (val if splits[d.doc_id]["fold"] == fold else train).append(d)
    return train, val

def holdout_docs(docs: list[Document], splits: dict) -> list[Document]:
    return [d for d in docs if d.doc_id in splits and splits[d.doc_id]["holdout"]]