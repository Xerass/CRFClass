"""Temperature scaling, decision thresholding, and calibration checks
Fitted on out-of-fold CV predictions"""

import torch
import torch.nn.functional as F

#for gridsearch
GRID = torch.linspace(0.05, 0.95, 19)

def fit_temperatures(logits: torch.Tensor, y: torch.Tensor, max_iter: int = 100) -> torch.Tensor:
    """One temperature per agenda: calibrated score = sigmoid(z_k / T_k)."""
    logits, y = logits.float(), y.float()
    log_t = torch.zeros(logits.shape[1], requires_grad=True)   # T = exp(log_t), kept within 0.05..20
    opt = torch.optim.LBFGS([log_t], max_iter=max_iter, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = F.binary_cross_entropy_with_logits(logits / log_t.clamp(-3, 3).exp(), y)
        loss.backward()
        return loss

    opt.step(closure)
    return log_t.detach().clamp(-3, 3).exp()


def reliability(probs: torch.Tensor, y: torch.Tensor, bins: int = 5) -> list[dict]:
    """for each bin: count, mean predicted score, observed fraction postiive, each document, agenda pair is one prediction"""
    p, t = probs.flatten(), y.flatten().float()
    idx = torch.bucketize(p, torch.linspace(0, 1, bins + 1)[1:-1])
    rows = []
    for b in range(bins):
        m = idx == b
        rows.append({"bin": b, "count": int(m.sum()),
                     "confidence": float(p[m].mean()) if m.any() else None,
                     "accuracy": float(t[m].mean()) if m.any() else None})
    return rows

def ece(probs: torch.Tensor, y: torch.Tensor, bins: int = 5) -> float:
    """Expected calibration error"""
    n = probs.numel()
    return sum(r["count"] / n * abs(r["confidence"] - r["accuracy"])
               for r in reliability(probs, y, bins) if r["count"])

def _exact_match(pred: torch.Tensor, y: torch.Tensor) -> float:
    """Exact match accuracy, each document, agenda pair is one prediction"""
    return float((pred == y.bool()).all(dim=1).float().mean())

def _assign_agendas(probs: torch.Tensor, threshold: torch.Tensor) -> torch.Tensor:
    """Same rule as classification.predict, if none passes take the top one"""
    pred = probs >= threshold
    top1 = F.one_hot(probs.argmax(dim=1), probs.shape[1]).bool()
    return torch.where(pred.any(dim=1, keepdim=True), pred, top1)

def tune_agenda_thresholds(probs: torch.Tensor, y: torch.Tensor, rounds: int = 3) -> torch.Tensor:
    """One threshold per agenda, chosen to maximise agenda exact-match accuracy.
    Coordinate ascent: sweep one agenda at a time, holding the others fixed."""
    threshold = torch.full((probs.shape[1],), 0.5)
    for _ in range(rounds):
        for k in range(len(threshold)):
            scores = []
            for g in GRID:
                threshold[k] = g
                scores.append(_exact_match(_assign_agendas(probs, threshold), y))
            threshold[k] = GRID[max(range(len(scores)), key=scores.__getitem__)]
    return threshold


def tune_sub_thresholds(sub_probs: torch.Tensor, y_sub: torch.Tensor, y_agenda: torch.Tensor, child_mask: torch.Tensor) -> torch.Tensor:
    """one shared threshold per parent agenda, chosen on the documents that actually have said agenda"""
    threshold = torch.full((child_mask.shape[0],), 0.5)
    for a in range(len(threshold)):
        kids, docs = child_mask[a].bool(), y_agenda[:, a].bool()
        if not kids.any() or not docs.any():
            continue
        p, t = sub_probs[docs][:, kids], y_sub[docs][:, kids]
        scores = [_exact_match(p >= g, t) for g in GRID]
        threshold[a] = GRID[max(range(len(scores)), key=scores.__getitem__)]
    return threshold
