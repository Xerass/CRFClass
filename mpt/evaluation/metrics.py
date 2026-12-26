"""Stage 1 (segmentation) and Stage 2 (classification) metrics."""
import numpy as np
from sklearn.metrics import f1_score, recall_score


# ---- Stage 1 ---------------------------------------------------------------
def tags_to_spans(tags: list[str]) -> set[tuple[str, int, int]]:
    """{(role, start, end)}. A span starts at B-X and runs through the following I-X."""
    spans = []
    for i, t in enumerate(tags):
        role = t[2:]
        if t.startswith("B-") or not spans or spans[-1][0] != role:
            spans.append([role, i, i])
        else:
            spans[-1][2] = i
    return {tuple(s) for s in spans}


def span_f1(gold: list[list[str]], pred: list[list[str]]) -> float:
    """A span counts only if its role and both boundaries match exactly (CoNLL-style)."""
    tp = n_gold = n_pred = 0
    for g, p in zip(gold, pred):
        gs, ps = tags_to_spans(g), tags_to_spans(p)
        tp += len(gs & ps)
        n_gold += len(gs)
        n_pred += len(ps)
    prec = tp / n_pred if n_pred else 0.0
    rec = tp / n_gold if n_gold else 0.0
    return 2 * prec * rec / (prec + rec) if prec + rec else 0.0


def block_metrics(gold: list[list[str]], pred: list[list[str]]) -> dict:
    """Block accuracy and macro F1 across roles (B-/I- prefix dropped)."""
    g = [t[2:] for doc in gold for t in doc]
    p = [t[2:] for doc in pred for t in doc]
    return {"block_accuracy": float(np.mean([a == b for a, b in zip(g, p)])),
            "macro_f1": float(f1_score(g, p, labels=sorted(set(g)), average="macro",
                                       zero_division=0))}


# ---- Stage 2 ---------------------------------------------------------------
def hierarchical_accuracy(pred_agenda, true_agenda, pred_sub, true_sub) -> dict:
    """Bool arrays [n_docs, n_labels]. A_end = A_primary * A_sub|primary."""
    agenda_ok = (pred_agenda == true_agenda).all(axis=1)
    sub_ok = (pred_sub == true_sub).all(axis=1)
    return {"agenda_exact": float(agenda_ok.mean()),
            "sub_given_agenda": float(sub_ok[agenda_ok].mean()) if agenda_ok.any() else 0.0,
            "end_to_end": float((agenda_ok & sub_ok).mean())}


def agenda_metrics(pred_agenda, true_agenda, agendas: list[str]) -> dict:
    """Per-agenda recall and F1, macro F1, and a confusion matrix
    C[i, j] = documents truly in agenda i that were predicted agenda j."""
    return {"recall": dict(zip(agendas, recall_score(true_agenda, pred_agenda, average=None,
                                                     zero_division=0).tolist())),
            "f1": dict(zip(agendas, f1_score(true_agenda, pred_agenda, average=None,
                                             zero_division=0).tolist())),
            "macro_f1": float(f1_score(true_agenda, pred_agenda, average="macro",
                                       zero_division=0)),
            "confusion": (true_agenda.astype(int).T @ pred_agenda.astype(int)).tolist()}


def category_accuracy(pred, true) -> float:
    return float((np.asarray(pred) == np.asarray(true)).mean())
