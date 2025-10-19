# Quick Start Guide

## Installation

1. **Prerequisites**
   ```bash
   # Python 3.11+ required
   python --version

   # Install uv package manager (recommended)
   curl -LsSf https://astral.sh/uv/install.sh | sh
   ```

2. **Install Dependencies**
   ```bash
   cd research/ssr-repeater
   uv pip install -e .
   ```

3. **Configure Environment**
   ```bash
   cp .env.example .env
   # Edit .env and add your OpenAI API key
   ```

## Running Your First Survey

### Step 1: Verify Data Files

Ensure you have the required data files:

```bash
# Check personas file
cat data/personas.json | jq '.personas | length'
# Should output: 15

# Check content file
cat data/content.json | jq '.contents | length'
# Should output: 5
```

### Step 2: Run Test Survey

Run a small test survey (2 personas × 2 contents × 2 repetitions = 8 evaluations):

```bash
python examples/run_survey.py --test
```

**Expected output:**
```
======================================================================
RUNNING TEST SURVEY (2 personas × 2 contents × 2 reps)
======================================================================

Survey Progress: 100%|████████████████████| 8/8 [00:45<00:00,  5.7s/eval]

======================================================================
SURVEY COMPLETE
======================================================================
Total evaluations: 8
Results saved to: data/results
Average expected rating: 3.75
======================================================================
```

### Step 3: Examine Results

Results are saved in three formats:

```bash
# View CSV results
cat data/results/survey_results_*.csv | head -5

# View JSON results
cat data/results/survey_results_*.json | jq '.results[0]'

# View summary statistics
cat data/results/survey_summary_*.json | jq '.statistics'
```

### Step 4: Run Full Survey

Once you're comfortable with the test, run the full survey:

```bash
# Full survey: 15 personas × 5 contents × 3 reps = 225 evaluations
# Estimated time: 15-20 minutes
# Estimated cost: ~$2-3

python examples/run_survey.py --full
```

**With custom settings:**
```bash
# Use fewer repetitions for faster testing
python examples/run_survey.py --full --reps 2

# Or specify exact limits
python examples/run_survey.py --personas 10 --contents 5 --reps 3
```

## Understanding Results

### Survey Results Structure

Each evaluation produces:

```json
{
  "timestamp": "2025-10-19T10:30:00",
  "persona_id": "persona_001",
  "persona_name": "Alex Johnson",
  "content_id": "content_001",
  "content_title": "Claude Code Best Practices",
  "repetition": 1,
  "text_response": "This is exactly the kind of content...",
  "probability_distribution": {
    "1": 0.05,  // 5% chance of rating 1
    "2": 0.10,  // 10% chance of rating 2
    "3": 0.15,  // 15% chance of rating 3
    "4": 0.45,  // 45% chance of rating 4 (most likely)
    "5": 0.25   // 25% chance of rating 5
  },
  "expected_rating": 3.75,      // Weighted average
  "most_likely_rating": 4,      // Mode
  "anchor_similarities": {
    "1": 0.45,  // Low similarity to "definitely won't return"
    "2": 0.58,
    "3": 0.72,
    "4": 0.89,  // High similarity to "would likely return"
    "5": 0.78
  }
}
```

### Key Metrics

**Expected Rating (E[R])**: Weighted average of ratings 1-5
- Formula: E[R] = Σ(rating_i × probability_i)
- Range: 1.0 to 5.0
- Interpretation: Continuous measure of return intent

**Most Likely Rating**: Rating with highest probability (mode)
- Range: 1 to 5
- Interpretation: Single best prediction

**Probability Distribution**: Softmax over anchor similarities
- Captures uncertainty in rating
- Sum always equals 1.0

## Basic Analysis

### Python Analysis

```python
import pandas as pd
import json

# Load results
with open('data/results/survey_results_*.json') as f:
    data = json.load(f)

df = pd.DataFrame(data['results'])

# Average rating by persona
persona_avg = df.groupby('persona_name')['expected_rating'].mean()
print(persona_avg.sort_values(ascending=False))

# Average rating by content
content_avg = df.groupby('content_title')['expected_rating'].mean()
print(content_avg.sort_values(ascending=False))

# Test-retest reliability (within-persona variance)
persona_std = df.groupby('persona_id')['expected_rating'].std()
print(f"Average within-persona std: {persona_std.mean():.3f}")
```

### Command Line Analysis

```bash
# Top content by average rating
cat data/results/survey_summary_*.json | \
  jq '.by_content | to_entries | sort_by(.value.mean_rating) | reverse | .[0:3]'

# Personas with highest engagement
cat data/results/survey_summary_*.json | \
  jq '.by_persona | to_entries | sort_by(.value.mean_rating) | reverse | .[0:5]'
```

## Programmatic Usage

### Single Rating

```python
import asyncio
from src import OpenAIClient, SSRRater, load_config

async def single_rating():
    config = load_config()
    client = OpenAIClient(api_key=config.openai_api_key)
    rater = SSRRater(client, temperature=1.0)

    persona = {
        "id": "test",
        "name": "Test User",
        "occupation": "Developer",
        "interests": ["AI", "coding"],
    }

    content = {
        "id": "test",
        "title": "Test Article",
        "description": "About AI development",
    }

    rating = await rater.rate(persona, content)
    print(f"Expected: {rating.expected_rating:.3f}")

    await client.close()

asyncio.run(single_rating())
```

### Custom Survey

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

async def custom_survey():
    config = load_config()
    client = OpenAIClient(api_key=config.openai_api_key)
    rater = SSRRater(client, temperature=1.0, cache_anchors=True)

    # Load specific personas and contents
    all_personas = load_personas("data/personas.json")
    all_contents = load_content("data/content.json")

    # Filter by criteria
    ai_personas = [p for p in all_personas if "AI" in p.get("persona_group", "")]
    ai_contents = [c for c in all_contents if c["category"] == "AI Development Tools"]

    # Run targeted survey
    simulator = SurveySimulator(rater, ai_personas, ai_contents, repetitions=3)
    results = await simulator.run_survey("data/results/ai_focused")

    await client.close()
    return results

asyncio.run(custom_survey())
```

## Troubleshooting

### Common Issues

**Problem**: `ModuleNotFoundError: No module named 'openai'`
```bash
# Solution: Install dependencies
uv pip install -e .
```

**Problem**: `ValueError: OpenAI API key is required`
```bash
# Solution: Set API key in .env
echo "OPENAI_API_KEY=your-key-here" >> .env
```

**Problem**: `FileNotFoundError: Personas file not found`
```bash
# Solution: Verify data files exist
ls -la data/personas.json data/content.json
```

**Problem**: Rate limit errors
```bash
# Solution: Reduce batch size or add delays
# Edit examples/run_survey.py and add:
await asyncio.sleep(1)  # After each evaluation
```

### Debugging

Enable debug logging:

```bash
python examples/run_survey.py --test --log-level DEBUG
```

View logs:

```bash
tail -f logs/survey_*.log
```

## Next Steps

1. **Explore Results**: Analyze patterns in persona-content matching
2. **Customize Anchors**: Edit `src/ssr/anchor.py` for different scales
3. **Add Personas**: Create new personas in `data/personas.json`
4. **Add Content**: Add blog posts to `data/content.json`
5. **Advanced Analysis**: Use Jupyter notebooks for visualization

## Additional Resources

- [Survey Simulator Documentation](./SURVEY_SIMULATOR.md)
- [OpenAI API Pricing](https://openai.com/api/pricing/)
- [SSR Methodology Paper](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=3491622)

## Quick Reference

### Environment Variables (.env)

```bash
OPENAI_API_KEY=sk-...
LLM_MODEL=gpt-4o-mini
EMBEDDING_MODEL=text-embedding-3-small
SURVEY_REPETITIONS=3
SURVEY_TEMPERATURE=0.7
DATA_DIR=data
RESULTS_DIR=data/results
```

### CLI Commands

```bash
# Test survey
python examples/run_survey.py --test

# Full survey
python examples/run_survey.py --full

# Custom limits
python examples/run_survey.py --personas 5 --contents 3 --reps 2

# With debug logging
python examples/run_survey.py --test --log-level DEBUG
```

### Import Patterns

```python
# Configuration and data loading
from src.config import load_config, load_personas, load_content

# LLM client
from src.llm.openai_client import OpenAIClient

# SSR rating
from src.ssr.rater import SSRRater, SSRRating

# Survey simulation
from src.survey.simulator import SurveySimulator, SurveyResult

# Or import all at once
from src import (
    OpenAIClient,
    SSRRater,
    SurveySimulator,
    load_config,
)
```
