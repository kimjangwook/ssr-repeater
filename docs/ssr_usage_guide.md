# SSR Algorithm Usage Guide

Complete guide to using the Semantic Similarity Rating (SSR) algorithm modules for measuring blog return intent.

## Table of Contents

1. [Overview](#overview)
2. [Module Structure](#module-structure)
3. [Quick Start](#quick-start)
4. [Detailed Usage](#detailed-usage)
5. [Examples](#examples)
6. [API Reference](#api-reference)

---

## Overview

The SSR (Semantic Similarity Rating) algorithm measures blog return intent by:

1. Generating free-text responses with an LLM
2. Embedding the response text
3. Calculating cosine similarity with pre-defined anchor statements
4. Applying softmax normalization to get probability distributions
5. Computing expected Likert scores

### Research Foundation

Based on the methodology from "Predicting Consumer Behavior with Semantic Similarity Ratings", adapted for blog content engagement measurement.

**Key Innovation**: Instead of traditional Likert scale questions, SSR allows respondents (or in this case, LLM personas) to provide free-text responses, which are then semantically mapped to anchor statements representing each point on the scale.

---

## Module Structure

```
src/ssr/
├── __init__.py          # Module exports
├── anchor.py            # Anchor statement definitions
├── similarity.py        # Similarity and probability functions
└── rating.py            # SSRRater class implementation
```

### Module Responsibilities

| Module | Purpose | Key Exports |
|--------|---------|-------------|
| `anchor.py` | Define Likert scale anchors | `RETURN_INTENT_ANCHORS`, `get_anchor_text()` |
| `similarity.py` | Mathematical operations | `cosine_similarity()`, `softmax()`, `calculate_expected_value()` |
| `rating.py` | Core SSR algorithm | `SSRRater`, `SSRResult` |

---

## Quick Start

### Installation

```bash
# Ensure dependencies are installed
uv pip install -e .
```

### Basic Usage

```python
import asyncio
from openai import AsyncOpenAI
from src.ssr.anchor import RETURN_INTENT_ANCHORS
from src.ssr.rating import SSRRater

async def main():
    # Initialize OpenAI client
    client = AsyncOpenAI(api_key="your-api-key")

    # Create SSR rater
    rater = SSRRater(
        openai_client=client,
        anchors=RETURN_INTENT_ANCHORS,
        embedding_model="text-embedding-3-small",
        llm_model="gpt-4o-mini",
        temperature=0.7
    )

    # Initialize anchor embeddings (do this once)
    await rater.initialize_anchors()

    # Define evaluation inputs
    persona = {
        "name": "Alex Johnson",
        "age": 34,
        "occupation": "Senior Developer",
        "interests": "AI, Cloud Architecture"
    }

    content = {
        "title": "Claude Code Best Practices",
        "description": "Comprehensive guide to AI-powered development",
        "key_topics": ["Agent architecture", "Prompt engineering"]
    }

    prompt_template = """You are {name}, a {age}-year-old {occupation}.
    Your interests include: {interests}

    You just discovered a blog post titled "{title}": {description}
    Key topics: {key_topics}

    Please describe your thoughts on this content and whether you would return to this blog."""

    # Run evaluation
    result = await rater.evaluate(persona, content, prompt_template)

    # Print results
    print(f"Expected Rating: {result.expected_rating:.2f}")
    print(f"Most Likely Rating: {result.most_likely_rating}")
    print(f"Probability Distribution: {result.probability_distribution}")
    print(f"\nResponse Preview: {result.text_response[:200]}...")

# Run
asyncio.run(main())
```

**Expected Output:**
```
Expected Rating: 4.23
Most Likely Rating: 4
Probability Distribution: [0.05, 0.10, 0.18, 0.42, 0.25]

Response Preview: This blog provides excellent technical content that is highly relevant
to my work as a Senior Developer. The topics on agent architecture and prompt engineering...
```

---

## Detailed Usage

### 1. Anchor Module (`anchor.py`)

#### Purpose
Defines the 5-point Likert scale anchors for blog return intent.

#### Anchor Statements

```python
from src.ssr.anchor import RETURN_INTENT_ANCHORS, get_anchor_text

# Access all anchors
print(RETURN_INTENT_ANCHORS)
# {1: "I will definitely not return...", 2: "I probably won't...", ...}

# Get specific anchor
anchor_3 = get_anchor_text(3)
print(anchor_3)
# "I'm neutral about returning to this blog..."
```

#### Anchor Design Principles

1. **Behavioral Indicators**: Each anchor includes specific actions (bookmark, subscribe, share)
2. **Clear Gradation**: Distinct differences between adjacent levels
3. **Return Intent Focus**: Measures likelihood of future visits, not just satisfaction
4. **Contextual Relevance**: Tailored for blog/content engagement (not product purchase)

### 2. Similarity Module (`similarity.py`)

#### Cosine Similarity

Measures semantic similarity between two embedding vectors.

```python
from src.ssr.similarity import cosine_similarity

# Calculate similarity
embedding_1 = [0.1, 0.2, 0.3, 0.4, 0.5]
embedding_2 = [0.2, 0.3, 0.4, 0.5, 0.6]

similarity = cosine_similarity(embedding_1, embedding_2)
print(f"Similarity: {similarity:.4f}")  # 0.9987 (very similar)
```

**Range**: -1 (opposite) to 1 (identical)

#### Softmax Normalization

Converts similarity scores to probability distribution.

```python
from src.ssr.similarity import softmax

# Similarity scores for 5 anchors
similarities = [0.45, 0.62, 0.78, 0.85, 0.71]

# Convert to probabilities
probabilities = softmax(similarities)
print(probabilities)  # [0.078, 0.120, 0.191, 0.256, 0.355]
print(f"Sum: {probabilities.sum():.6f}")  # 1.000000
```

**Temperature Parameter**:
- `temperature < 1.0`: Sharper distribution (emphasizes highest similarities)
- `temperature = 1.0`: Standard softmax (default)
- `temperature > 1.0`: Flatter distribution (more uniform)

```python
# Compare temperature effects
probs_sharp = softmax(similarities, temperature=0.5)   # [0.04, 0.08, 0.16, 0.33, 0.39]
probs_flat = softmax(similarities, temperature=2.0)    # [0.14, 0.16, 0.19, 0.23, 0.28]
```

#### Expected Value Calculation

Computes weighted average (expected Likert score).

```python
from src.ssr.similarity import calculate_expected_value

ratings = [1, 2, 3, 4, 5]
probabilities = [0.05, 0.10, 0.18, 0.42, 0.25]

expected = calculate_expected_value(ratings, probabilities)
print(f"Expected Rating: {expected:.2f}")  # 3.72
```

### 3. Rating Module (`rating.py`)

#### SSRRater Class

Core implementation of the SSR algorithm.

##### Initialization

```python
from openai import AsyncOpenAI
from src.ssr.anchor import RETURN_INTENT_ANCHORS
from src.ssr.rating import SSRRater

client = AsyncOpenAI(api_key="your-key")

rater = SSRRater(
    openai_client=client,
    anchors=RETURN_INTENT_ANCHORS,
    embedding_model="text-embedding-3-small",  # OpenAI embedding model
    llm_model="gpt-4o-mini",                   # LLM for generating responses
    temperature=0.7,                           # LLM sampling temperature
    softmax_temperature=1.0                    # Softmax normalization temperature
)
```

##### Anchor Initialization

**Important**: Must be called once before evaluations to pre-compute anchor embeddings.

```python
await rater.initialize_anchors()
```

This embeds all 5 anchor statements and caches them to avoid redundant API calls.

##### Single Evaluation

```python
persona = {
    "name": "Emily Roberts",
    "occupation": "Growth Marketing Manager",
    "location": "London",
    "interests": "Data-driven marketing, Google Analytics"
}

content = {
    "title": "Google Analytics MCP Automation",
    "description": "Step-by-step guide to building automated analytics workflows",
    "key_topics": ["MCP integration", "Python scripts", "Dashboard automation"]
}

prompt_template = """You are {name}, a {occupation} in {location}.
Your interests: {interests}

You discovered a blog post: "{title}"
Description: {description}
Topics covered: {key_topics}

Describe your thoughts on this content and whether you'd return to this blog."""

result = await rater.evaluate(
    persona=persona,
    content=content,
    prompt_template=prompt_template,
    metadata={"persona_id": "p007", "content_id": "c003"}
)
```

##### Batch Evaluation

For multiple persona-content pairs, use batch evaluation with concurrency control.

```python
evaluations = [
    {
        "persona": persona_1,
        "content": content_1,
        "prompt_template": prompt_template_1,
        "metadata": {"iteration": 1, "persona_id": "p001"}
    },
    {
        "persona": persona_2,
        "content": content_2,
        "prompt_template": prompt_template_2,
        "metadata": {"iteration": 1, "persona_id": "p002"}
    },
    # ... more evaluations
]

results = await rater.evaluate_batch(
    evaluations=evaluations,
    max_concurrent=5  # Limit concurrent API calls
)

# Process results
for result in results:
    print(f"Persona: {result.metadata['persona_id']}")
    print(f"Expected Rating: {result.expected_rating:.2f}")
    print(f"Most Likely: {result.most_likely_rating}\n")
```

#### SSRResult Dataclass

```python
@dataclass
class SSRResult:
    text_response: str                      # Free-text response from LLM
    response_embedding: List[float]         # Embedding vector
    anchor_similarities: Dict[int, float]   # Similarity to each anchor (1-5)
    probability_distribution: List[float]   # Softmax probabilities for ratings
    expected_rating: float                  # Expected Likert score
    most_likely_rating: int                 # Rating with highest probability
    metadata: Optional[Dict[str, Any]]      # Additional info
```

**Accessing Results:**

```python
result = await rater.evaluate(persona, content, prompt)

# Response text
print(result.text_response)

# Ratings
print(f"Expected: {result.expected_rating:.2f}")      # 4.23
print(f"Most Likely: {result.most_likely_rating}")    # 4

# Probability distribution
print(f"P(rating=1): {result.probability_distribution[0]:.3f}")  # 0.045
print(f"P(rating=5): {result.probability_distribution[4]:.3f}")  # 0.267

# Anchor similarities
for rating, similarity in result.anchor_similarities.items():
    print(f"Similarity to anchor {rating}: {similarity:.3f}")

# Export to dict
result_dict = result.to_dict()
```

---

## Examples

### Example 1: Single Persona-Content Evaluation

```python
import asyncio
from openai import AsyncOpenAI
from src.ssr import SSRRater, RETURN_INTENT_ANCHORS

async def evaluate_single():
    client = AsyncOpenAI(api_key="your-key")
    rater = SSRRater(client, RETURN_INTENT_ANCHORS)
    await rater.initialize_anchors()

    persona = {
        "name": "Dr. Michael Lee",
        "age": 40,
        "occupation": "Research Scientist",
        "interests": "Graph Neural Networks, RAG architecture"
    }

    content = {
        "title": "GraphRAG: Advanced AI Architecture",
        "description": "Deep dive into GraphRAG implementation",
        "key_topics": ["Knowledge graphs", "Multi-agent systems"]
    }

    prompt = """You are {name}, a {occupation}.
    Interests: {interests}

    Evaluate: "{title}" - {description}
    Topics: {key_topics}

    Would you return to this blog?"""

    result = await rater.evaluate(persona, content, prompt)

    print("=== SSR Evaluation Result ===")
    print(f"Persona: {persona['name']}")
    print(f"Content: {content['title']}")
    print(f"\nExpected Rating: {result.expected_rating:.2f}/5.00")
    print(f"Most Likely Rating: {result.most_likely_rating}/5")
    print(f"\nProbability Distribution:")
    for i, prob in enumerate(result.probability_distribution, 1):
        bar = "█" * int(prob * 50)
        print(f"  Rating {i}: {prob:.3f} {bar}")
    print(f"\nLLM Response (first 200 chars):")
    print(result.text_response[:200] + "...")

asyncio.run(evaluate_single())
```

### Example 2: Repeated Measurements for Reliability

```python
async def test_reliability():
    """Test SSR consistency by repeating the same evaluation."""
    client = AsyncOpenAI(api_key="your-key")
    rater = SSRRater(client, RETURN_INTENT_ANCHORS, temperature=0.7)
    await rater.initialize_anchors()

    persona = {"name": "Alex", "occupation": "Developer"}
    content = {"title": "Test Blog", "description": "Test content"}
    prompt = "You are {name}. Evaluate: {title}"

    # Repeat 5 times
    results = []
    for i in range(5):
        result = await rater.evaluate(
            persona, content, prompt,
            metadata={"iteration": i + 1}
        )
        results.append(result)

    # Analyze consistency
    ratings = [r.expected_rating for r in results]
    mean_rating = sum(ratings) / len(ratings)
    variance = sum((r - mean_rating) ** 2 for r in ratings) / len(ratings)

    print(f"Mean Rating: {mean_rating:.2f}")
    print(f"Variance: {variance:.4f}")
    print(f"Individual Ratings: {[f'{r:.2f}' for r in ratings]}")

asyncio.run(test_reliability())
```

### Example 3: Cross-Content Comparison

```python
async def compare_contents():
    """Compare return intent across different content types."""
    client = AsyncOpenAI(api_key="your-key")
    rater = SSRRater(client, RETURN_INTENT_ANCHORS)
    await rater.initialize_anchors()

    persona = {
        "name": "Sophie Tremblay",
        "occupation": "Data Analyst",
        "interests": "Python automation, Data visualization"
    }

    contents = [
        {
            "id": "analytics",
            "title": "Google Analytics MCP",
            "description": "Automated analytics workflows"
        },
        {
            "id": "datamesh",
            "title": "Data Mesh Architecture",
            "description": "Distributed data ownership"
        },
        {
            "id": "graphrag",
            "title": "GraphRAG Implementation",
            "description": "Knowledge graph integration"
        }
    ]

    prompt = "You are {name}, {occupation}. Interests: {interests}\nEvaluate: {title}"

    results = {}
    for content in contents:
        result = await rater.evaluate(persona, content, prompt)
        results[content["id"]] = result.expected_rating

    # Print comparison
    print(f"Return Intent Ratings for {persona['name']}:\n")
    for content_id, rating in sorted(results.items(), key=lambda x: x[1], reverse=True):
        print(f"  {content_id:12s}: {rating:.2f}/5.00")

asyncio.run(compare_contents())
```

---

## API Reference

### Module: `anchor.py`

#### Constants

**`RETURN_INTENT_ANCHORS: Dict[int, str]`**
- Anchor statements for ratings 1-5
- Maps Likert scale points to descriptive text

#### Functions

**`validate_anchors() -> bool`**
- Validates anchor configuration
- Raises `ValueError` if invalid

**`get_anchor_text(rating: int) -> str`**
- Returns anchor text for a rating
- Args: `rating` (1-5)
- Raises: `ValueError` for invalid ratings

**`get_all_anchors() -> Dict[int, str]`**
- Returns copy of all anchors

---

### Module: `similarity.py`

#### Functions

**`cosine_similarity(vector1, vector2) -> float`**
- Calculates cosine similarity between two vectors
- Args: Two vectors (lists or numpy arrays)
- Returns: Similarity score (-1 to 1)
- Raises: `ValueError`, `ZeroDivisionError`

**`softmax(values, temperature=1.0) -> NDArray[np.float64]`**
- Converts values to probability distribution
- Args:
  - `values`: Input values
  - `temperature`: Temperature parameter (default 1.0)
- Returns: Probability array (sums to 1.0)
- Raises: `ValueError`

**`calculate_expected_value(values, probabilities) -> float`**
- Computes weighted average
- Args: `values` and `probabilities` (same length)
- Returns: Expected value
- Raises: `ValueError`

**`pairwise_cosine_similarity(vectors) -> NDArray[np.float64]`**
- Calculates pairwise similarity matrix
- Args: List/array of vectors
- Returns: Symmetric similarity matrix

---

### Module: `rating.py`

#### Classes

**`SSRResult`**

Dataclass for evaluation results.

Attributes:
- `text_response: str` - LLM-generated response
- `response_embedding: List[float]` - Response embedding vector
- `anchor_similarities: Dict[int, float]` - Similarity scores (rating → similarity)
- `probability_distribution: List[float]` - Probabilities for ratings 1-5
- `expected_rating: float` - Expected Likert score
- `most_likely_rating: int` - Rating with max probability
- `metadata: Optional[Dict[str, Any]]` - Additional metadata

Methods:
- `to_dict() -> Dict[str, Any]` - Convert to dictionary

**`SSRRater`**

Main SSR algorithm implementation.

Constructor:
```python
SSRRater(
    openai_client: AsyncOpenAI,
    anchors: Dict[int, str],
    embedding_model: str = "text-embedding-3-small",
    llm_model: str = "gpt-4o-mini",
    temperature: float = 0.7,
    softmax_temperature: float = 1.0
)
```

Methods:

**`async initialize_anchors() -> None`**
- Pre-computes anchor embeddings
- Must be called once before evaluations

**`async evaluate(persona, content, prompt_template, metadata=None) -> SSRResult`**
- Evaluates single persona-content pair
- Args:
  - `persona: Dict[str, Any]` - Persona attributes
  - `content: Dict[str, Any]` - Content attributes
  - `prompt_template: str` - Prompt with placeholders
  - `metadata: Optional[Dict]` - Additional metadata
- Returns: `SSRResult`

**`async evaluate_batch(evaluations, max_concurrent=5) -> List[SSRResult]`**
- Evaluates multiple pairs concurrently
- Args:
  - `evaluations: List[Dict]` - List of evaluation configs
  - `max_concurrent: int` - Concurrency limit
- Returns: `List[SSRResult]`

---

## Best Practices

### 1. Prompt Engineering

**Good Prompt Template:**
```python
prompt = """You are {name}, a {age}-year-old {occupation} in {location}.

Background:
- Your interests: {interests}
- Your technical level: {technical_level}

You just discovered this blog post:
Title: {title}
Description: {description}
Topics: {key_topics}

Please describe:
1. How relevant is this to your work/interests?
2. Would you return for similar content?
3. What would make you bookmark or share this?

Respond naturally, as if discussing with a colleague."""
```

**Avoid:**
- Leading questions that bias responses
- Asking directly for numeric ratings (defeats SSR purpose)
- Overly generic prompts lacking persona context

### 2. Anchor Design

When creating custom anchors:
- Include specific behavioral indicators
- Ensure equal psychological distance between levels
- Use consistent language/structure across all anchors
- Test with diverse personas to validate gradation

### 3. Temperature Settings

**LLM Temperature** (response generation):
- `0.0-0.3`: Deterministic, factual responses
- `0.5-0.8`: Balanced creativity and consistency (recommended)
- `0.9-1.5`: Creative, diverse responses

**Softmax Temperature** (probability normalization):
- `< 1.0`: Sharper distributions (use when high-confidence is important)
- `1.0`: Standard (recommended default)
- `> 1.0`: Flatter distributions (use for more nuanced analysis)

### 4. Performance Optimization

**Batch Processing:**
```python
# Instead of sequential evaluations
for evaluation in evaluations:
    result = await rater.evaluate(...)  # Slow

# Use batch evaluation
results = await rater.evaluate_batch(
    evaluations,
    max_concurrent=10  # Adjust based on API rate limits
)
```

**Caching:**
- Call `initialize_anchors()` once at startup
- Reuse same `SSRRater` instance for multiple evaluations
- Pre-compute persona/content embeddings if reusing them

### 5. Error Handling

```python
from openai import RateLimitError, APIError

try:
    result = await rater.evaluate(persona, content, prompt)
except RateLimitError:
    # Handle rate limiting (backoff and retry)
    pass
except APIError as e:
    # Handle API errors
    logger.error(f"OpenAI API error: {e}")
except ValueError as e:
    # Handle validation errors (missing prompt placeholders, etc.)
    logger.error(f"Validation error: {e}")
```

---

## Troubleshooting

### Common Issues

**Issue**: `RuntimeError: Anchors not initialized`
- **Solution**: Call `await rater.initialize_anchors()` before evaluations

**Issue**: `ValueError: Missing required placeholder in prompt`
- **Solution**: Ensure all `{placeholders}` in prompt template exist in persona/content dicts

**Issue**: API rate limits exceeded
- **Solution**: Reduce `max_concurrent` in batch evaluation or add delays

**Issue**: Inconsistent ratings (high variance)
- **Solution**: Lower LLM temperature or refine prompt to reduce ambiguity

---

## References

- **Research Paper**: "Predicting Consumer Behavior with Semantic Similarity Ratings"
- **OpenAI Embeddings**: https://platform.openai.com/docs/guides/embeddings
- **Project Documentation**: `/docs/01_작업계획.md`

---

**Last Updated**: 2025-10-19
**Version**: 1.0.0
