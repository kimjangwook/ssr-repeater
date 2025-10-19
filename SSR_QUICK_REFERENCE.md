# SSR Algorithm Quick Reference

**One-page reference for using the SSR (Semantic Similarity Rating) modules**

---

## 🚀 Quick Start (3 Steps)

```python
import asyncio
from openai import AsyncOpenAI
from src.ssr import SSRRater, RETURN_INTENT_ANCHORS

async def main():
    # 1. Initialize
    client = AsyncOpenAI(api_key="your-key")
    rater = SSRRater(client, RETURN_INTENT_ANCHORS)
    await rater.initialize_anchors()

    # 2. Define inputs
    persona = {"name": "Alex", "occupation": "Developer"}
    content = {"title": "Claude Code Guide"}
    prompt = "You are {name}, {occupation}. Evaluate: {title}"

    # 3. Evaluate
    result = await rater.evaluate(persona, content, prompt)
    print(f"Rating: {result.expected_rating:.2f}/5")

asyncio.run(main())
```

---

## 📦 Modules Overview

| Module | Purpose | Key Exports |
|--------|---------|-------------|
| `anchor.py` | Define Likert anchors | `RETURN_INTENT_ANCHORS`, `get_anchor_text()` |
| `similarity.py` | Math operations | `cosine_similarity()`, `softmax()`, `calculate_expected_value()` |
| `rating.py` | SSR algorithm | `SSRRater`, `SSRResult` |

---

## 🎯 Core Functions

### Anchor Module
```python
from src.ssr import RETURN_INTENT_ANCHORS, get_anchor_text

# Get all anchors (Dict[int, str])
anchors = RETURN_INTENT_ANCHORS  # {1: "...", 2: "...", ..., 5: "..."}

# Get specific anchor text
text = get_anchor_text(3)  # Returns anchor for rating 3
```

### Similarity Module
```python
from src.ssr import cosine_similarity, softmax, calculate_expected_value

# Cosine similarity (returns -1 to 1)
sim = cosine_similarity(embedding1, embedding2)

# Softmax normalization (returns probabilities summing to 1.0)
probs = softmax([0.8, 0.6, 0.4, 0.3, 0.2], temperature=1.0)

# Expected value (weighted average)
expected = calculate_expected_value([1, 2, 3, 4, 5], probs)
```

### Rating Module
```python
from src.ssr import SSRRater, SSRResult

# Initialize rater
rater = SSRRater(
    openai_client=client,
    anchors=RETURN_INTENT_ANCHORS,
    embedding_model="text-embedding-3-small",  # Optional
    llm_model="gpt-4o-mini",                   # Optional
    temperature=0.7,                           # Optional
    softmax_temperature=1.0                    # Optional
)

# Pre-compute anchor embeddings (call once)
await rater.initialize_anchors()

# Single evaluation
result = await rater.evaluate(persona, content, prompt_template)

# Batch evaluation
results = await rater.evaluate_batch(evaluations, max_concurrent=5)
```

---

## 📊 SSRResult Object

```python
result = await rater.evaluate(...)

# Access attributes
result.text_response              # str: LLM-generated response
result.response_embedding         # List[float]: Embedding vector
result.anchor_similarities        # Dict[int, float]: Similarity to each anchor
result.probability_distribution   # List[float]: Probabilities for ratings 1-5
result.expected_rating            # float: Expected Likert score
result.most_likely_rating         # int: Rating with highest probability
result.metadata                   # Dict: Additional info

# Export to dict
result_dict = result.to_dict()
```

---

## ⚙️ Configuration Options

### LLM Temperature
- `0.0-0.3`: Deterministic, consistent responses
- `0.5-0.8`: **Recommended** - balanced creativity and consistency
- `0.9-1.5`: Creative, diverse responses

### Softmax Temperature
- `< 1.0`: Sharper distribution (emphasizes max similarity)
- `1.0`: **Default** - standard softmax
- `> 1.0`: Flatter distribution (more uniform probabilities)

### Batch Concurrency
```python
results = await rater.evaluate_batch(
    evaluations,
    max_concurrent=10  # Adjust based on API rate limits
)
```

---

## 📝 Prompt Template Best Practices

### ✅ Good Prompt
```python
prompt = """You are {name}, a {age}-year-old {occupation} in {location}.
Your interests: {interests}

You discovered this blog post:
Title: {title}
Description: {description}
Topics: {key_topics}

Describe your thoughts on this content and whether you'd return to this blog."""
```

### ❌ Avoid
- Direct rating questions ("Rate this from 1-5")
- Leading questions
- Overly generic prompts lacking persona context

---

## 🔢 Anchor Statements

```python
RETURN_INTENT_ANCHORS = {
    1: "I will definitely not return...",     # Definite non-return
    2: "I probably won't return...",          # Probable non-return
    3: "I'm neutral about returning...",      # Neutral
    4: "I would likely return...",            # Likely return
    5: "I will definitely return and follow..." # Definite return
}
```

Each anchor includes behavioral indicators: bookmark, subscribe, share.

---

## 🧪 Testing Example

```python
# Run test
pytest tests/test_ssr_modules.py -v

# Test specific module
pytest tests/test_ssr_modules.py::TestAnchorModule -v

# Test with output
pytest tests/test_ssr_modules.py -v -s
```

---

## 💡 Common Patterns

### Single Evaluation
```python
result = await rater.evaluate(
    persona={"name": "Alex", "occupation": "Developer"},
    content={"title": "Blog Post", "description": "..."},
    prompt_template="You are {name}. Evaluate: {title}",
    metadata={"iteration": 1, "persona_id": "p001"}
)
```

### Batch Evaluation
```python
evaluations = [
    {
        "persona": persona1,
        "content": content1,
        "prompt_template": prompt,
        "metadata": {"id": "eval_001"}
    },
    # ... more evaluations
]

results = await rater.evaluate_batch(evaluations, max_concurrent=5)
```

### Reliability Testing (Repeated Measures)
```python
results = []
for i in range(5):  # Repeat 5 times
    result = await rater.evaluate(
        persona, content, prompt,
        metadata={"iteration": i + 1}
    )
    results.append(result)

# Analyze consistency
ratings = [r.expected_rating for r in results]
mean = sum(ratings) / len(ratings)
variance = sum((r - mean) ** 2 for r in ratings) / len(ratings)
```

---

## 🚨 Error Handling

```python
from openai import RateLimitError, APIError

try:
    result = await rater.evaluate(persona, content, prompt)
except RuntimeError:
    # Anchors not initialized
    await rater.initialize_anchors()
except RateLimitError:
    # Rate limit - implement backoff
    await asyncio.sleep(60)
except APIError as e:
    # API error
    logger.error(f"API error: {e}")
except ValueError as e:
    # Validation error (missing placeholders, etc.)
    logger.error(f"Validation error: {e}")
```

---

## 📈 Performance Tips

1. **Initialize anchors once**: Call `initialize_anchors()` once at startup
2. **Reuse rater**: Don't create new `SSRRater` for each evaluation
3. **Batch processing**: Use `evaluate_batch()` for multiple evaluations
4. **Adjust concurrency**: Set `max_concurrent` based on API rate limits
5. **Cache embeddings**: Pre-compute persona/content embeddings if reusing

---

## 📚 Documentation

- **Complete Guide**: `/docs/ssr_usage_guide.md` (734 lines)
- **Implementation Summary**: `/docs/ssr_implementation_summary.md` (458 lines)
- **Test Examples**: `/tests/test_ssr_modules.py` (462 lines)
- **Checklist**: `/IMPLEMENTATION_CHECKLIST.md`

---

## 💰 API Costs

**Per Evaluation** (gpt-4o-mini + text-embedding-3-small):
- LLM completion: ~$0.0008
- Embedding: ~$0.00001
- **Total**: ~$0.0008 per evaluation

**Example: 225 evaluations** (15 personas × 5 contents × 3 iterations):
- Total cost: ~$0.18
- Time (sequential): ~5 minutes
- Time (concurrent, max=10): ~30-60 seconds

---

## 🔍 Debugging Checklist

- [ ] Environment variables set (OPENAI_API_KEY)
- [ ] Dependencies installed (`uv pip install -e .`)
- [ ] Anchors initialized (`await rater.initialize_anchors()`)
- [ ] Prompt placeholders match persona/content keys
- [ ] API key valid and has credits
- [ ] Rate limits not exceeded (reduce `max_concurrent`)

---

## 📞 Quick Help

**Issue**: RuntimeError: Anchors not initialized
**Fix**: Call `await rater.initialize_anchors()` before evaluations

**Issue**: ValueError: Missing required placeholder
**Fix**: Ensure all `{placeholders}` in prompt exist in persona/content dicts

**Issue**: High variance in ratings
**Fix**: Lower LLM temperature (e.g., 0.3) or refine prompt

**Issue**: RateLimitError
**Fix**: Reduce `max_concurrent` or add delays between batches

---

**Version**: 1.0.0 | **Updated**: 2025-10-19 | **Author**: Claude Code
