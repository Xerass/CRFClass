"""Linear chain CRF implementation for segmentation tasks."""

import torch
from torch import nn

NEG = -1e4 #score for impossible transitions


def build_tags(roles_cfg: dict) -> tuple[list[str], torch.Tensor, torch.Tensor]:
    """From roles.yaml -> (tags, allowed [T, T], start_allowed [T]).
    Rules: I-X only after B-X / I-X; a new section (B-Y) only where allowed_next permits it,
    or when repeating the same role, or when either role is free (Other); start with B- only."""
    roles = roles_cfg["roles"]
    allowed_next = roles_cfg.get("allowed_next", {})
    free = set(roles_cfg.get("free_roles", ["Other"]))
    tags = [f"{p}-{r}" for r in roles for p in ("B", "I")]

    allowed = torch.zeros(len(tags), len(tags), dtype=torch.bool)
    for i, a in enumerate(tags):
        ra = a[2:]
        for j, b in enumerate(tags):
            rb = b[2:]
            if b.startswith("I-"):
                allowed[i, j] = ra == rb
            else:
                allowed[i, j] = ra == rb or ra in free or rb in free or rb in allowed_next.get(ra, [])
    start_allowed = torch.tensor([t.startswith("B-") for t in tags])
    return tags, allowed, start_allowed


def encode_tags(tags: list[str], annotation: list[str]) -> torch.Tensor:
    """Encode a list of tags into a tensor of indices."""
    index = {t: i for i, t in enumerate(tags)}
    return torch.tensor([index[t] for t in annotation], dtype=torch.long)

class CRF(nn.Module):
    """Linear Chain CRF implementation"""

    def __init__(self, in_dim: int, allowed: torch.Tensor, start_allowed: torch.Tensor, dropout: float = 0.1):
        super().__init__()
        n_tags = allowed.shape[0]
        self.emit = nn.Sequential(nn.Dropout(dropout), nn.Linear(in_dim, n_tags)) #psi
        self.trans = nn.Parameter(torch.zeros(n_tags, n_tags))
        self.start = nn.Parameter(torch.zeros(n_tags))
        self.end = nn.Parameter(torch.zeros(n_tags))
        self.register_buffer("allowed", allowed)
        self.register_buffer("start_allowed", start_allowed)

    def _scores(self, x):
        """Emissions and masked transitions, masking here means masked entries get no gradient and stay
        impossible throughout the process"""
        e = self.emit(x)
        trans = self.trans.masked_fill(~self.allowed, NEG)
        start = self.start.masked_fill(~self.start_allowed, NEG)
        return e, trans, start, self.end

    @staticmethod
    def _alpha(e, trans, start):
        a = start + e[0]
        out = [a]
        for i in range(1, len(e)):
            a = torch.logsumexp(a[:, None] + trans, dim = 0) + e[i]
            out.append(a)
        return torch.stack(out)

    def nll(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
"""Linear-chain CRF over a document's block sequence. Impossible transitions are masked
inside the transition matrix, during both training and decoding."""
import torch
from torch import nn

NEG = -1e4  # "impossible" score; large negative instead of -inf for numerical safety


def build_tags(roles_cfg: dict) -> tuple[list[str], torch.Tensor, torch.Tensor]:
    """From roles.yaml -> (tags, allowed [T, T], start_allowed [T]).
    Rules: I-X only after B-X / I-X; a new section (B-Y) only where allowed_next permits it,
    or when repeating the same role, or when either role is free (Other); start with B- only."""
    roles = roles_cfg["roles"]
    allowed_next = roles_cfg.get("allowed_next", {})
    free = set(roles_cfg.get("free_roles", ["Other"]))
    tags = [f"{p}-{r}" for r in roles for p in ("B", "I")]

    allowed = torch.zeros(len(tags), len(tags), dtype=torch.bool)
    for i, a in enumerate(tags):
        ra = a[2:]
        for j, b in enumerate(tags):
            rb = b[2:]
            if b.startswith("I-"):
                allowed[i, j] = ra == rb
            else:
                allowed[i, j] = ra == rb or ra in free or rb in free or rb in allowed_next.get(ra, [])
    start_allowed = torch.tensor([t.startswith("B-") for t in tags])
    return tags, allowed, start_allowed


def encode_tags(tags: list[str], annotation: list[str]) -> torch.Tensor:
    index = {t: i for i, t in enumerate(tags)}
    return torch.tensor([index[t] for t in annotation], dtype=torch.long)


class CRF(nn.Module):
    def __init__(self, in_dim: int, allowed: torch.Tensor, start_allowed: torch.Tensor,
                 dropout: float = 0.1):
        super().__init__()
        n_tags = allowed.shape[0]
        self.emit = nn.Sequential(nn.Dropout(dropout), nn.Linear(in_dim, n_tags))  # psi
        self.trans = nn.Parameter(torch.zeros(n_tags, n_tags))                      # phi
        self.start = nn.Parameter(torch.zeros(n_tags))
        self.end = nn.Parameter(torch.zeros(n_tags))
        self.register_buffer("allowed", allowed)
        self.register_buffer("start_allowed", start_allowed)

    def _scores(self, x):
        """Emissions + masked transitions. Masking here (not in the parameters) means
        masked entries get no gradient and stay impossible after any number of steps."""
        e = self.emit(x)                                           # [n, T]
        trans = self.trans.masked_fill(~self.allowed, NEG)
        start = self.start.masked_fill(~self.start_allowed, NEG)
        return e, trans, start, self.end

    @staticmethod
    def _alpha(e, trans, start):
        a = start + e[0]
        out = [a]
        for i in range(1, len(e)):
            a = torch.logsumexp(a[:, None] + trans, dim=0) + e[i]
            out.append(a)
        return torch.stack(out)                                    # [n, T]

    def nll(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Negative log-likelihood of one document's gold tag sequence."""
        e, trans, start, end = self._scores(x)
        gold = (start[y[0]] + e[torch.arange(len(y)), y].sum()
                + trans[y[:-1], y[1:]].sum() + end[y[-1]])
        log_z = torch.logsumexp(self._alpha(e, trans, start)[-1] + end, dim=0)
        return log_z - gold

    @torch.no_grad()
    def marginals(self, x: torch.Tensor) -> torch.Tensor:
        """P(y_i | x) per block via forward-backward. [n, T], rows sum to 1."""
        e, trans, start, end = self._scores(x)
        alpha = self._alpha(e, trans, start)
        beta = [end]
        for i in range(len(e) - 1, 0, -1):
            beta.append(torch.logsumexp(trans + (e[i] + beta[-1])[None, :], dim=1))
        beta = torch.stack(beta[::-1])
        log_z = torch.logsumexp(alpha[-1] + end, dim=0)
        return (alpha + beta - log_z).exp()

    @torch.no_grad()
    def decode(self, x: torch.Tensor) -> list[int]:
        """Viterbi: most likely tag sequence."""
        e, trans, start, end = self._scores(x)
        score = start + e[0]
        back = []
        for i in range(1, len(e)):
            best, idx = (score[:, None] + trans).max(dim=0)
            score = best + e[i]
            back.append(idx)
        last = int((score + end).argmax())
        path = [last]
        for idx in reversed(back):
            last = int(idx[last])
            path.append(last)
        return path[::-1]

def segmentation_confidence(marginals: torch.Tensor, block_ids: list[int]) -> float:
    """c = min over the classifier-input blocks of max_y P(y_i | x)."""
    if not block_ids:
        return 1.0
    return float(marginals[block_ids].max(dim=1).values.min())