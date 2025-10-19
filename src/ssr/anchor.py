"""
Anchor Statements Module

Defines anchor statements for the Semantic Similarity Rating (SSR) methodology.
These anchors represent fixed reference points on the Likert scale for measuring
blog return intent.

Reference:
    Based on the SSR methodology from "Predicting Consumer Behavior with
    Semantic Similarity Ratings" (adapted for blog content engagement).
"""

from typing import Dict

# Anchor statements for blog return intent (5-point Likert scale)
RETURN_INTENT_ANCHORS: Dict[int, str] = {
    1: (
        "I will definitely not return to this blog. The content is not relevant "
        "to my work or interests at all, and I see no value in following it. "
        "I would not bookmark, subscribe, or share any of this content."
    ),
    2: (
        "I probably won't return to this blog. While the content has some merit, "
        "it doesn't align well enough with my needs to justify bookmarking or "
        "following. I might reference it once if needed, but I won't actively "
        "seek out new content from this source."
    ),
    3: (
        "I'm neutral about returning to this blog. The content is decent but not "
        "particularly compelling. I might come back if a specific topic interests "
        "me or if I see it recommended again. I'm unlikely to subscribe, but I "
        "might bookmark a few useful articles."
    ),
    4: (
        "I would likely return to this blog. The content is relevant and well-written. "
        "I can see myself checking back for similar articles or subscribing to updates. "
        "I would bookmark valuable posts and occasionally share them with colleagues "
        "who might benefit from this content."
    ),
    5: (
        "I will definitely return to this blog and follow it regularly. This is "
        "exactly the kind of high-quality, relevant content I've been looking for. "
        "I'll bookmark it, subscribe to updates, and actively share it with my "
        "network. This blog will become one of my go-to resources."
    ),
}


def validate_anchors() -> bool:
    """
    Validate that all required anchor points are defined.

    Returns:
        bool: True if all anchors (1-5) are present and non-empty.

    Raises:
        ValueError: If any anchor is missing or empty.
    """
    required_points = {1, 2, 3, 4, 5}
    actual_points = set(RETURN_INTENT_ANCHORS.keys())

    if required_points != actual_points:
        missing = required_points - actual_points
        extra = actual_points - required_points
        raise ValueError(
            f"Invalid anchor configuration. Missing: {missing}, Extra: {extra}"
        )

    for point, text in RETURN_INTENT_ANCHORS.items():
        if not text or not text.strip():
            raise ValueError(f"Anchor {point} has empty text")

    return True


def get_anchor_text(rating: int) -> str:
    """
    Get the anchor statement for a specific rating.

    Args:
        rating: Likert scale rating (1-5).

    Returns:
        str: The anchor statement text.

    Raises:
        ValueError: If rating is not in valid range (1-5).
    """
    if rating not in RETURN_INTENT_ANCHORS:
        raise ValueError(f"Invalid rating: {rating}. Must be 1-5.")

    return RETURN_INTENT_ANCHORS[rating]


def get_all_anchors() -> Dict[int, str]:
    """
    Get all anchor statements as a dictionary.

    Returns:
        Dict[int, str]: Dictionary mapping ratings (1-5) to anchor texts.
    """
    return RETURN_INTENT_ANCHORS.copy()


# Validate anchors on module import
validate_anchors()
