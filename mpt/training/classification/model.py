"""section-wise SciBERT and one attention pooling and output head per decision"""

import torch
from torch import nn
from transformers import AutoModel, AutoTokenizer

class SectionEncoder(nn.Module):
    """One vector per section, long sections are chunked and their vectors averaged"""

    def __init__(self, name:str, max_tokens: int = 512, train_top_layers: int = 0):
        super().__init__()
        self.max_tokens = max_tokens
        self.tokenizer = AutoTokenizer.from_pretrained(name)
        self.bert = AutoModel.from_pretrained(name, add_pooling_layer=False)
        self.bert.requires_grad_(False)
        if train_top_layers > 0:
            for layer in self.bert.encoder.layer[-train_top_layers:]:
                layer.requires_grad_(True)
            self.bert.gradient_checkpointing_enable({"use_reentrant": False})


    @property
    def dim(self) -> int:
        """Embedding dimension"""
        return self.bert.config.hidden_size

    def forward(self, docs: list[list[str | None]]) -> tuple[torch.Tensor, torch.Tensor]:
        """docs: B documents x m sections (none = missing) -> vectors [B,m,d], mas [B,m]"""
        device = self.bert.device
        mask = torch.tensor([[bool(s) for s in doc] for doc in docs], device=device)
        texts = [s for doc in docs for s in doc if s]

        enc = self.tokenizer(texts, max_length=self.max_tokens, truncation=True, padding=True,
                             return_overflowing_tokens=True, return_tensors="pt").to(device)
        owner = enc.pop("overflow_to_sample_mapping")       # which section each chunk is from
        cls = self.bert(**enc).last_hidden_state[:, 0]

        summed = cls.new_zeros(len(texts), self.dim).index_add(0, owner, cls)
        means = summed / torch.bincount(owner, minlength=len(texts))[:, None]
        out = means.new_zeros(*mask.shape, self.dim)
        out[mask] = means
        return out, mask

class AttentionPool(nn.Module):
    def __init__(self, dim: int, hidden: int):
        super().__init__()
        self.W = nn.Linear(dim, hidden)
        self.w = nn.Linear(hidden, 1, bias=False)

    def forward(self, s, mask):
        scores = self.w(torch.tanh(self.W(s))).squeeze(-1).float()
        a = scores.masked_fill(~mask, float("-inf")).softmax(dim=-1)
        return (a[..., None] * s).sum(dim=1), a

class AgendaClassifier(nn.Module):
    """encoder = None: inputs are cached vectors,mask pairs, else list of section texts"""
    def __init__(self, dim: int, n_agendas: int, n_subs: int, hidden: int = 256,
                 dropout: float = 0.1, encoder: SectionEncoder | None = None):
        super().__init__()
        self.encoder = encoder
        sizes = {"agenda": n_agendas, "sub": n_subs, "category": 2}
        self.pools = nn.ModuleDict({h: AttentionPool(dim, hidden) for h in sizes})
        self.heads = nn.ModuleDict({h: nn.Sequential(nn.Dropout(dropout), nn.Linear(dim, n))
                                    for h, n in sizes.items()})

    def forward(self, inputs: list) -> tuple[dict, dict]:
        """-> (logits per head, attention weights per head)."""
        if self.encoder is not None:
            s, mask = self.encoder(inputs)
        else:
            device = next(self.parameters()).device
            s = torch.stack([v for v, _ in inputs]).to(device)
            mask = torch.stack([m for _, m in inputs]).to(device)
        logits, attention = {}, {}
        for h in self.heads:
            pooled, attention[h] = self.pools[h](s, mask)
            logits[h] = self.heads[h](pooled).float()
        return logits, attention


def predict(logits: dict, child_mask: torch.Tensor, agenda_thr=0.5, sub_thr=0.5) -> dict:
    """Only children of predicted agendas can be assigned."""
    p = logits["agenda"].sigmoid()
    agenda = p >= agenda_thr
    top1 = nn.functional.one_hot(p.argmax(dim=1), p.shape[1]).bool()
    agenda = torch.where(agenda.any(dim=1, keepdim=True), agenda, top1)# never empty as it always tries to get a top rank
    valid = (agenda.float() @ child_mask) > 0
    return {"agenda": agenda,
            "sub": (logits["sub"].sigmoid() >= sub_thr) & valid,
            "category": logits["category"].argmax(dim=1)}