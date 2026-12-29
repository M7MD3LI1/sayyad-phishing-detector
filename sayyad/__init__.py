"""Sayyad: phishing URL detection from lexical features, with explanations."""

from .explain import explain, rules_score, verdict
from .features import (
    FEATURE_NAMES,
    MODEL_FEATURES,
    canonical_host,
    extract_features,
    feature_vector,
    model_feature_vector,
)

__all__ = [
    "FEATURE_NAMES",
    "MODEL_FEATURES",
    "canonical_host",
    "model_feature_vector",
    "extract_features",
    "feature_vector",
    "explain",
    "rules_score",
    "verdict",
]
__version__ = "1.0.0"
