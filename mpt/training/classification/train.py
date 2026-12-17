"""A single epoch for both phases, frozen and fine tuned"""

import torch
import torch.nn.functional as F
from .model import AgendaClassifier, SectionEncoder, predict

Example = tuple #placeholder

@torch.no_grad()
def cache_sections(encoder: SectionEncoder, docs: list[list[str | None]]) -> list[tuple]:
    """Phase 1: runs scibert once per document and keep the section vectors"""
    encoder.eval()
    out = []
    for doc in docs:
        s, mask = encoder([doc])
        out.append((s[0].cpu(), mask[0].cpu()))
    return out

def hierarchical_loss(logits, y, child_mask, weights, lambda_sub, lambda_type):
    """L = L_primary + lambda_s * L_sub + lambda_t * L_type"""
    primary = F.binary_cross_entropy_with_logits(
        logits["agenda"], y["agenda"], weight=weights["agenda"], reduction="none").sum(1).mean()
    sub = F.binary_cross_entropy_with_logits(
        logits["sub"], y["sub"], weight=weights["sub"], reduction="none")
    true_children = (y["agenda"] @ child_mask) > 0          # only children of the true agendas
    sub = (sub * true_children).sum(1).mean()
    category = F.cross_entropy(logits["category"], y["category"], weight=weights["category"])
    return primary + lambda_sub * sub + lambda_type * category

def _step(model, batch, child_mask, weights, cfg, bf16):
    device = child_mask.device
    y = {k: torch.stack([ex[1][k] for ex in batch]).to(device) for k in batch[0][1]}
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16):
        logits, _ = model([ex[0] for ex in batch])
    loss = hierarchical_loss(logits, y, child_mask, weights, cfg["lambda_sub"], cfg["lambda_type"])
    return loss, logits, y

@torch.no_grad()
def evaluate(model, data, child_mask, weights, cfg, phase) -> dict:
    model.eval()
    loss_sum, correct = 0.0, 0
    for i in range(0, len(data), phase["batch_size"]):
        batch = data[i:i + phase["batch_size"]]
        loss, logits, y = _step(model, batch, child_mask, weights, cfg, phase["bf16"])
        loss_sum += loss.item() * len(batch)
        pred = predict(logits, child_mask)["agenda"]
        correct += (pred == y["agenda"].bool()).all(dim=1).sum().item()
    return {"val_loss": loss_sum / len(data), "val_agenda_exact": correct / len(data)}

def train_classifier(model: AgendaClassifier, train: list[Example], val: list[Example], child_mask: torch.Tensor, weights: dict, cfg: dict, phase: dict, run=None) -> AgendaClassifier:
    """cfg = config["classifier]; phase = cfg["frozen] or [finetune, AdamW and eary stopping is used, call set_seed beforehand"""
    device = next(model.parameters()).device
    child_mask = child_mask.to(device)
    weights = {k: w.to(device) for k, w in weights.items()}

    groups = [{"params": [*model.pools.parameters(), *model.heads.parameters()], "lr": phase["lr"]}]
    if model.encoder is not None:
        groups.append({"params": [p for p in model.encoder.parameters() if p.requires_grad],
                       "lr": phase["lr_encoder"]})
    opt = torch.optim.AdamW(groups, weight_decay=phase["weight_decay"])

    best, best_state, bad = float("inf"), None, 0
    for epoch in range(phase["max_epochs"]):
        model.train()
        total = 0.0
        batches = torch.randperm(len(train)).split(phase["batch_size"])
        for i, idx in enumerate(batches, 1):
            batch = [train[k] for k in idx.tolist()]
            loss, _, _ = _step(model, batch, child_mask, weights, cfg, phase["bf16"])
            (loss / phase["grad_accum"]).backward()
            if i % phase["grad_accum"] == 0 or i == len(batches):
                opt.step()
                opt.zero_grad()
            total += loss.item() * len(batch)

        metrics = evaluate(model, val, child_mask, weights, cfg, phase)
        if run is not None:
            run.log(epoch=epoch, train_loss=total / len(train), **metrics)
        if metrics["val_loss"] < best:
            best, bad = metrics["val_loss"], 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= phase["patience"]:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model