"""Stage 2: section-wise SciBERT encoder, level-specific attention heads, hierarchy, losses."""
from .labels import build_label_space, class_weights, encode_labels
from .model import AgendaClassifier, SectionEncoder, predict
from .train import cache_sections, train_classifier