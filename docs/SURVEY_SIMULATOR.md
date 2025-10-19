# Survey Simulator Documentation

## Overview

The Survey Simulator module provides large-scale SSR (Semantic Similarity Rating) survey execution capabilities. It automates the process of running surveys across all persona × content combinations with multiple repetitions for reliability testing.

## Architecture

```
┌─────────────────────────────────────────────────────────┐
│                   SurveySimulator                       │
│                                                          │
│  - Orchestrates survey execution                        │
│  - Manages progress tracking                            │
│  - Handles intermediate result saving                   │
│  - Exports results to CSV and JSON                      │
└──────────────────┬──────────────────────────────────────┘
                   │
                   ▼
┌─────────────────────────────────────────────────────────┐
│                      SSRRater                           │
│                                                          │
│  - Generates persona responses                          │
│  - Calculates semantic similarities                     │
│  - Computes probability distributions                   │
│  - Produces expected ratings                            │
└──────────────────┬──────────────────────────────────────┘
                   │
                   ▼
┌─────────────────────────────────────────────────────────┐
│                   OpenAIClient                          │
│                                                          │
│  - LLM text generation                                  │
│  - Embedding generation                                 │
│  - Batch processing                                     │
│  - Retry logic and error handling                       │
└─────────────────────────────────────────────────────────┘
```

## Core Components

### 1. Config Module (`src/config.py`)

Handles configuration management and data loading.

**Key Functions:**

```python
from src.config import load_config, load_personas, load_content

# Load configuration from environment variables
config = load_config()

# Load personas from JSON
personas = load_personas("data/personas.json")

# Load content from JSON
contents = load_content("data/content.json")
```

**Configuration:**

```python
@dataclass
class Config:
    openai_api_key: str
    llm_model: str = "gpt-4o-mini"
    embedding_model: str = "text-embedding-3-small"
    survey_repetitions: int = 3
    survey_temperature: float = 0.7
    data_dir: Path = Path("data")
    results_dir: Path = Path("data/results")
```

### 2. SSR Rater (`src/ssr/rater.py`)

Implements the Semantic Similarity Rating methodology.

**Usage:**

```python
from src.llm.openai_client import OpenAIClient
from src.ssr.rater import SSRRater

# Initialize client and rater
client = OpenAIClient(api_key="your-key")
rater = SSRRater(client, temperature=1.0, cache_anchors=True)

# Perform rating
rating = await rater.rate(persona, content)

print(f"Expected rating: {rating.expected_rating:.3f}")
print(f"Most likely: {rating.most_likely_rating}")
print(f"Probabilities: {rating.probability_distribution}")
```

**SSRRating Object:**

```python
@dataclass
class SSRRating:
    text_response: str                      # LLM-generated response
    response_embedding: List[float]         # Embedding vector
    anchor_embeddings: Dict[int, List[float]]
    anchor_similarities: Dict[int, float]   # Similarity to each anchor (1-5)
    probability_distribution: Dict[int, float]  # Softmax probabilities
    expected_rating: float                  # Weighted average
    most_likely_rating: int                 # Mode (highest probability)
```

### 3. Survey Simulator (`src/survey/simulator.py`)

Orchestrates large-scale survey execution.

**Basic Usage:**

```python
from src.survey.simulator import SurveySimulator

# Initialize simulator
simulator = SurveySimulator(
    ssr_rater=rater,
    personas=personas,
    contents=contents,
    repetitions=3,
)

# Run survey
results = await simulator.run_survey(
    output_dir="data/results",
    save_frequency=10,  # Save every 10 evaluations
)
```

**Features:**

- **Async Execution**: Fast parallel processing
- **Progress Tracking**: Real-time progress bar with tqdm
- **Intermediate Saving**: Resilience against API failures
- **Comprehensive Export**: CSV and JSON formats
- **Summary Statistics**: Automatic aggregation by persona and content

## Data Formats

### Input: Personas JSON

```json
{
  "personas": [
    {
      "id": "persona_001",
      "name": "Alex Johnson",
      "age": 34,
      "occupation": "Senior Developer",
      "interests": ["AI", "coding"],
      "goals": ["Improve productivity"],
      "pain_points": ["Repetitive tasks"]
    }
  ]
}
```

### Input: Content JSON

```json
{
  "contents": [
    {
      "id": "content_001",
      "title": "AI Development Guide",
      "description": "Comprehensive guide...",
      "key_topics": ["LLM", "best practices"],
      "category": "AI Tools",
      "difficulty_level": "intermediate"
    }
  ]
}
```

### Output: Survey Results CSV

```csv
timestamp,persona_id,persona_name,content_id,content_title,repetition,expected_rating,most_likely_rating,prob_1,prob_2,prob_3,prob_4,prob_5,sim_1,sim_2,sim_3,sim_4,sim_5,text_response_preview
2025-10-19T10:30:00,persona_001,Alex Johnson,content_001,AI Development Guide,1,4.23,4,0.05,0.10,0.15,0.45,0.25,0.45,0.58,0.72,0.89,0.78,"This is exactly what I've been looking for..."
```

### Output: Survey Results JSON

```json
{
  "metadata": {
    "timestamp": "2025-10-19T10:30:00",
    "total_personas": 15,
    "total_contents": 5,
    "repetitions": 3,
    "total_evaluations": 225
  },
  "results": [
    {
      "timestamp": "2025-10-19T10:30:00",
      "persona_id": "persona_001",
      "persona_name": "Alex Johnson",
      "content_id": "content_001",
      "content_title": "AI Development Guide",
      "repetition": 1,
      "text_response": "This is exactly...",
      "probability_distribution": {
        "1": 0.05,
        "2": 0.10,
        "3": 0.15,
        "4": 0.45,
        "5": 0.25
      },
      "expected_rating": 4.23,
      "most_likely_rating": 4,
      "anchor_similarities": {
        "1": 0.45,
        "2": 0.58,
        "3": 0.72,
        "4": 0.89,
        "5": 0.78
      }
    }
  ]
}
```

### Output: Summary Statistics JSON

```json
{
  "metadata": {
    "timestamp": "2025-10-19T10:45:00",
    "total_personas": 15,
    "total_contents": 5,
    "repetitions": 3,
    "total_evaluations": 225
  },
  "statistics": {
    "expected_rating": {
      "mean": 3.67,
      "std": 0.89,
      "min": 1.23,
      "max": 4.98,
      "median": 3.82
    },
    "most_likely_rating": {
      "mode": 4,
      "distribution": {
        "1": 12,
        "2": 23,
        "3": 45,
        "4": 89,
        "5": 56
      }
    }
  },
  "by_persona": {
    "persona_001": {
      "name": "Alex Johnson",
      "count": 15,
      "mean_rating": 4.23,
      "std_rating": 0.34
    }
  },
  "by_content": {
    "content_001": {
      "title": "AI Development Guide",
      "count": 45,
      "mean_rating": 4.01,
      "std_rating": 0.56
    }
  }
}
```

## Usage Examples

### Example 1: Quick Test Survey

```python
import asyncio
from src import (
    OpenAIClient,
    SSRRater,
    SurveySimulator,
    load_config,
    load_personas,
    load_content,
)

async def main():
    # Setup
    config = load_config()
    client = OpenAIClient(api_key=config.openai_api_key)
    rater = SSRRater(client, temperature=1.0)

    # Load data (limited for testing)
    personas = load_personas("data/personas.json")[:2]
    contents = load_content("data/content.json")[:2]

    # Run survey
    simulator = SurveySimulator(rater, personas, contents, repetitions=2)
    results = await simulator.run_survey("data/results/test")

    # Cleanup
    await client.close()

    print(f"Completed: {len(results)} evaluations")

asyncio.run(main())
```

### Example 2: Full Survey with Custom Settings

```python
async def run_full_survey():
    config = load_config()

    client = OpenAIClient(
        api_key=config.openai_api_key,
        llm_model="gpt-4o-mini",
        embedding_model="text-embedding-3-small",
    )

    rater = SSRRater(
        client=client,
        temperature=1.0,
        cache_anchors=True,  # Pre-compute anchor embeddings
    )

    # Load all personas and content
    personas = load_personas("data/personas.json")
    contents = load_content("data/content.json")

    # 15 personas × 5 contents × 3 reps = 225 evaluations
    simulator = SurveySimulator(
        ssr_rater=rater,
        personas=personas,
        contents=contents,
        repetitions=3,
    )

    results = await simulator.run_survey(
        output_dir="data/results/full_survey",
        save_frequency=10,  # Save every 10 evals
    )

    await client.close()

    return results
```

### Example 3: Single Rating (No Survey)

```python
async def single_rating():
    config = load_config()
    client = OpenAIClient(api_key=config.openai_api_key)
    rater = SSRRater(client, temperature=1.0)

    persona = {
        "id": "p1",
        "name": "Test User",
        "occupation": "Developer",
        "interests": ["AI", "coding"],
    }

    content = {
        "id": "c1",
        "title": "Test Article",
        "description": "About AI development",
        "key_topics": ["LLM", "tools"],
    }

    rating = await rater.rate(persona, content)

    print(f"Response: {rating.text_response}")
    print(f"Expected: {rating.expected_rating:.3f}")
    print(f"Probs: {rating.probability_distribution}")

    await client.close()
```

## Command-Line Interface

Use the provided example script:

```bash
# Test survey (2×2×2 = 8 evaluations)
python examples/run_survey.py --test

# Custom limits
python examples/run_survey.py --personas 5 --contents 3 --reps 2

# Full survey (all personas and contents)
python examples/run_survey.py --full

# With debug logging
python examples/run_survey.py --test --log-level DEBUG
```

## Performance Considerations

### API Calls

Each evaluation requires:
- 1 LLM call (text generation)
- 2 embedding calls (response + anchors if not cached)

**Total for N personas × M contents × R reps:**
- LLM calls: N × M × R
- Embedding calls: N × M × R + 5 (anchors, one-time if cached)

**Example:**
- 15 personas × 5 contents × 3 reps = 225 evaluations
- ~225 LLM calls + ~225 embedding calls = 450 API calls
- With caching: ~225 LLM calls + ~230 embedding calls

### Cost Estimation

**GPT-4o-mini + text-embedding-3-small (as of 2025):**
- LLM: ~$0.15 per 1M input tokens, ~$0.60 per 1M output tokens
- Embeddings: ~$0.02 per 1M tokens

**Example (225 evaluations):**
- LLM: ~$2-3 (assuming 500 tokens input, 200 output per call)
- Embeddings: ~$0.10
- **Total: ~$2-3**

### Optimization Tips

1. **Cache anchors**: Set `cache_anchors=True` in SSRRater
2. **Batch processing**: Already implemented in simulator
3. **Adjust repetitions**: Use 2-3 for testing, 5-10 for publication
4. **Intermediate saving**: Set `save_frequency` to avoid losing progress

## Error Handling

The simulator includes comprehensive error handling:

1. **Individual failures**: Logged and skipped, survey continues
2. **Intermediate saves**: Periodic checkpoints during execution
3. **Rate limiting**: Automatic retry with exponential backoff
4. **Final export**: Always saves completed results

Check logs in `logs/survey_*.log` for detailed error information.

## SSR Methodology

### Anchor Statements (1-5 Likert Scale)

The system uses 5 predefined anchor statements representing different levels of blog return intent:

- **1**: "I will definitely not return..." (No interest)
- **2**: "I probably won't return..." (Low interest)
- **3**: "I'm neutral about returning..." (Neutral)
- **4**: "I would likely return..." (High interest)
- **5**: "I will definitely return and follow..." (Very high interest)

### Rating Process

1. **Response Generation**: LLM generates persona's authentic response
2. **Embedding**: Convert response and anchors to vectors
3. **Similarity**: Calculate cosine similarity to each anchor
4. **Probability**: Apply softmax to get probability distribution
5. **Expected Rating**: Weighted average: E[R] = Σ(rating_i × prob_i)

### Example Calculation

```
Similarities:     [0.45, 0.58, 0.72, 0.89, 0.78]
After softmax:    [0.05, 0.10, 0.15, 0.45, 0.25]
Expected rating:  1×0.05 + 2×0.10 + 3×0.15 + 4×0.45 + 5×0.25 = 3.75
Most likely:      4 (highest probability)
```

## Troubleshooting

### Common Issues

**1. "OpenAI API key is required"**
- Solution: Set `OPENAI_API_KEY` in `.env` file

**2. "Personas file not found"**
- Solution: Ensure `data/personas.json` exists

**3. Rate limit errors**
- Solution: Reduce batch size or add delays between calls

**4. Out of memory**
- Solution: Process in smaller batches, reduce personas/contents

### Debug Mode

Enable detailed logging:

```python
from loguru import logger

logger.add("debug.log", level="DEBUG")
```

Or via CLI:

```bash
python examples/run_survey.py --test --log-level DEBUG
```

## Best Practices

1. **Start small**: Test with 2×2×2 before full survey
2. **Monitor costs**: Track API usage in OpenAI dashboard
3. **Version data**: Keep timestamped copies of input JSONs
4. **Validate results**: Check summary statistics for anomalies
5. **Document settings**: Record model versions and parameters

## References

- [OpenAI API Documentation](https://platform.openai.com/docs)
- [Semantic Similarity Rating Paper](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=3491622)
- [SSR-Repeater GitHub](https://github.com/yourusername/ssr-repeater)
