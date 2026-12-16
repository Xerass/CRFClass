"""Converts taxonomy.yaml and document label into tensors"""

import torch

def build_label_space(taxonomy: dict) -> tuple[list[str], list[tuple[str, str]], torch.Tensor]:
    """Builds label space based on taxonomy, agendas, sub-agendas as tuple pairs, child mask"""
    agendas = list(taxonomy["agendas"])
    subs = [(a, s) for a in agendas for s in taxonomy["agendas"][a]]
    child_mask = torch.zeros(len(agendas), len(subs))
    for j, (a, _) in enumerate(subs):
        child_mask[agendas.index(a), j] = 1.0
    return agendas, subs, child_mask

def encode_labels(labels, agendas: list[str], subs: list[tuple[str, str]]) -> dict:
    """Returns a dictionary of encoded labels for agendas and sub-agendas"""
    return {
        "agenda": torch.tensor([float(a in labels.agendas) for a in agendas]),
        "sub": torch.tensor([float(s in labels.sub_agendas.get(a, [])) for a, s in subs]),
        "category": torch.tensor(["Research", "Development"].index(labels.category)),
    }

def class_weights(counts: torch.Tensor, cap: float = 10.0) -> torch.Tensor:
    """Inverse frequency class weights with optional cap"""
    w = 1.0 / counts.float().clamp(min = 1)
    return (w / w.mean()).clamp(max=cap)