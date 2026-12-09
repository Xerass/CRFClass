""" Seeding utilities for reproducible results. """

import random
import numpy as np

def set_seed(seed: int) -> None:
    """Seed Python, NumPy and torch (if installed)."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass