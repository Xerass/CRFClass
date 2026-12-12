"""Trainer for the CRF with AdamW, early stopping on validation NLL"""

import copy
import torch
from .crf import CRF

Doc = tuple[torch.Tensor, torch.Tensor] #block features [n,d]and rag ids [n]

@torch.no_grad()
def mean_nll(model: CRF, docs: list[Doc]) -> float:
    model.eval()
    return sum(model.nll(x, y).item() for x, y in docs) / max(len(docs), 1)

def train_crf(model: CRF, train: list[Doc], val: list[Doc], cfg: dict, run = None) -> CRF:
    """One document per step. Returns the model at its best validation NLL.
    Call set_seed() beforehand; the shuffle uses torch's global generator."""
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    best, best_state, bad = float("inf"), copy.deepcopy(model.state_dict()), 0

    for epoch in range(cfg["max_epochs"]):
        model.train()
        total = 0.0
        for k in torch.randperm(len(train)).tolist():
            x, y = train[k]
            loss = model.nll(x, y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item()

        val_nll = mean_nll(model, val)
        if run is not None:
            run.log(epoch=epoch, train_nll=total / len(train), val_nll=val_nll)
        if val_nll < best:
            best, best_state, bad = val_nll, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= cfg["patience"]:
                break

    model.load_state_dict(best_state)
    return model
