"""
Similarity Calculation Module

Implements cosine similarity and probability normalization functions for the
Semantic Similarity Rating (SSR) methodology.

Reference:
    Based on the SSR methodology from "Predicting Consumer Behavior with
    Semantic Similarity Ratings" which uses:
    1. Cosine similarity to measure semantic distance
    2. Softmax normalization to convert similarities to probabilities
"""

from typing import List, Union
import numpy as np
from numpy.typing import NDArray


def cosine_similarity(
    vector1: Union[List[float], NDArray[np.float64]],
    vector2: Union[List[float], NDArray[np.float64]],
) -> float:
    """
    Calculate cosine similarity between two vectors.

    Cosine similarity measures the cosine of the angle between two vectors,
    ranging from -1 (opposite) to 1 (identical). For normalized embeddings,
    it equals the dot product.

    Args:
        vector1: First embedding vector (can be list or numpy array).
        vector2: Second embedding vector (can be list or numpy array).

    Returns:
        float: Cosine similarity score between -1 and 1.

    Raises:
        ValueError: If vectors have different dimensions or are empty.
        ZeroDivisionError: If either vector has zero magnitude.

    Example:
        >>> v1 = [1.0, 2.0, 3.0]
        >>> v2 = [2.0, 3.0, 4.0]
        >>> similarity = cosine_similarity(v1, v2)
        >>> print(f"{similarity:.4f}")
        0.9926
    """
    # Convert to numpy arrays if needed
    v1 = np.array(vector1, dtype=np.float64)
    v2 = np.array(vector2, dtype=np.float64)

    # Validate inputs
    if v1.size == 0 or v2.size == 0:
        raise ValueError("Vectors cannot be empty")

    if v1.shape != v2.shape:
        raise ValueError(
            f"Vectors must have same dimensions. Got {v1.shape} and {v2.shape}"
        )

    # Calculate norms
    norm1 = np.linalg.norm(v1)
    norm2 = np.linalg.norm(v2)

    # Handle zero vectors
    if norm1 == 0 or norm2 == 0:
        raise ZeroDivisionError(
            "Cannot calculate cosine similarity with zero-magnitude vector"
        )

    # Calculate cosine similarity
    similarity = np.dot(v1, v2) / (norm1 * norm2)

    # Clip to valid range to handle numerical errors
    similarity = np.clip(similarity, -1.0, 1.0)

    return float(similarity)


def softmax(
    values: Union[List[float], NDArray[np.float64]], temperature: float = 1.0
) -> NDArray[np.float64]:
    """
    Apply softmax function to convert similarity scores to probability distribution.

    The softmax function normalizes a vector of values into a probability distribution
    where all values sum to 1.0. Temperature parameter controls the "sharpness":
    - temperature < 1: Makes distribution more peaked (emphasizes max values)
    - temperature = 1: Standard softmax
    - temperature > 1: Makes distribution more uniform

    Args:
        values: Input values (typically cosine similarities).
        temperature: Temperature parameter for controlling distribution sharpness.
                    Must be positive. Default is 1.0.

    Returns:
        NDArray[np.float64]: Probability distribution (sums to 1.0).

    Raises:
        ValueError: If values is empty or temperature is non-positive.

    Example:
        >>> similarities = [0.8, 0.6, 0.4, 0.3, 0.2]
        >>> probs = softmax(similarities)
        >>> print(probs)
        [0.349 0.251 0.184 0.138 0.078]
        >>> print(f"Sum: {probs.sum():.6f}")
        Sum: 1.000000
    """
    # Convert to numpy array
    vals = np.array(values, dtype=np.float64)

    # Validate inputs
    if vals.size == 0:
        raise ValueError("Values cannot be empty")

    if temperature <= 0:
        raise ValueError(f"Temperature must be positive. Got {temperature}")

    # Scale by temperature
    scaled_vals = vals / temperature

    # Subtract max for numerical stability (prevents overflow)
    # This doesn't change the result due to softmax properties
    scaled_vals = scaled_vals - np.max(scaled_vals)

    # Calculate exponentials
    exp_vals = np.exp(scaled_vals)

    # Normalize to probability distribution
    probabilities = exp_vals / np.sum(exp_vals)

    return probabilities


def calculate_expected_value(
    values: Union[List[float], NDArray[np.float64]],
    probabilities: Union[List[float], NDArray[np.float64]],
) -> float:
    """
    Calculate expected value (weighted average) given values and probabilities.

    This is used in SSR to calculate the expected Likert rating:
    E[Rating] = Σ(rating_i × probability_i)

    Args:
        values: Values (e.g., Likert ratings 1-5).
        probabilities: Corresponding probabilities (must sum to ~1.0).

    Returns:
        float: Expected value (weighted average).

    Raises:
        ValueError: If arrays have different lengths or probabilities don't sum to ~1.0.

    Example:
        >>> ratings = [1, 2, 3, 4, 5]
        >>> probs = [0.1, 0.2, 0.3, 0.3, 0.1]
        >>> expected = calculate_expected_value(ratings, probs)
        >>> print(f"{expected:.2f}")
        3.10
    """
    # Convert to numpy arrays
    vals = np.array(values, dtype=np.float64)
    probs = np.array(probabilities, dtype=np.float64)

    # Validate inputs
    if vals.size != probs.size:
        raise ValueError(
            f"Values and probabilities must have same length. "
            f"Got {vals.size} and {probs.size}"
        )

    # Check that probabilities sum to ~1.0 (with tolerance for floating point errors)
    prob_sum = np.sum(probs)
    if not np.isclose(prob_sum, 1.0, atol=1e-6):
        raise ValueError(
            f"Probabilities must sum to 1.0. Got {prob_sum:.6f}. "
            f"Consider using softmax() to normalize."
        )

    # Calculate expected value
    expected = np.sum(vals * probs)

    return float(expected)


def pairwise_cosine_similarity(
    vectors: Union[List[List[float]], NDArray[np.float64]]
) -> NDArray[np.float64]:
    """
    Calculate pairwise cosine similarity matrix for a set of vectors.

    Args:
        vectors: List or array of vectors, shape (n_vectors, embedding_dim).

    Returns:
        NDArray[np.float64]: Similarity matrix of shape (n_vectors, n_vectors).

    Raises:
        ValueError: If input is empty or vectors have inconsistent dimensions.

    Example:
        >>> vectors = [[1, 0], [0, 1], [1, 1]]
        >>> sim_matrix = pairwise_cosine_similarity(vectors)
        >>> print(sim_matrix)
        [[1.    0.    0.707]
         [0.    1.    0.707]
         [0.707 0.707 1.   ]]
    """
    # Convert to numpy array
    vecs = np.array(vectors, dtype=np.float64)

    # Validate input
    if vecs.size == 0:
        raise ValueError("Vectors cannot be empty")

    if vecs.ndim != 2:
        raise ValueError(f"Expected 2D array, got shape {vecs.shape}")

    n_vectors = vecs.shape[0]

    # Calculate all pairwise similarities
    similarity_matrix = np.zeros((n_vectors, n_vectors), dtype=np.float64)

    for i in range(n_vectors):
        for j in range(i, n_vectors):
            if i == j:
                similarity_matrix[i, j] = 1.0
            else:
                sim = cosine_similarity(vecs[i], vecs[j])
                similarity_matrix[i, j] = sim
                similarity_matrix[j, i] = sim  # Symmetric

    return similarity_matrix
