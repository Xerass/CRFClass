"""20% stratified holdout + 5-fold CV assignment (persisted once)."""
from .splits import fold_docs, holdout_docs, load_splits, make_splits, save_splits