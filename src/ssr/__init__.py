"""
SSR (Semantic Similarity Rating) Module

Implements the Semantic Similarity Rating methodology for measuring blog return intent
through LLM-generated responses and anchor-based similarity calculations.

This module provides:
- Anchor statements for Likert scale ratings
- Cosine similarity and softmax functions
- SSRRater class for conducting SSR evaluations
- Legacy SSRCalculator and ConsistencyMetrics for backwards compatibility

Reference:
    Based on "Predicting Consumer Behavior with Semantic Similarity Ratings"
    adapted for blog content engagement measurement.
"""

# New SSR methodology components
from src.ssr.anchor import (
    RETURN_INTENT_ANCHORS,
    get_anchor_text,
    get_all_anchors,
    validate_anchors,
)
from src.ssr.similarity import (
    cosine_similarity,
    softmax,
    calculate_expected_value,
    pairwise_cosine_similarity,
)
from src.ssr.rating import SSRRater, SSRResult

# Legacy components (if they exist)
try:
    from src.ssr.calculator import SSRCalculator
    from src.ssr.metrics import ConsistencyMetrics

    _legacy_available = True
except ImportError:
    _legacy_available = False

__all__ = [
    # Anchor module
    "RETURN_INTENT_ANCHORS",
    "get_anchor_text",
    "get_all_anchors",
    "validate_anchors",
    # Similarity module
    "cosine_similarity",
    "softmax",
    "calculate_expected_value",
    "pairwise_cosine_similarity",
    # Rating module
    "SSRRater",
    "SSRResult",
]

# Add legacy components if available
if _legacy_available:
    __all__.extend(["SSRCalculator", "ConsistencyMetrics"])
