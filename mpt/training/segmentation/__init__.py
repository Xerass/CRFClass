"""Stage 1: masked linear-chain CRF (PyTorch), rule-based and independent-block baselines."""
from .baselines import BlockClassifier, rule_based_tags
from .crf import CRF, build_tags, encode_tags, segmentation_confidence
from .train import train_crf