# SSR Survey - Installation & Setup Guide

## Quick Start

### 1. Install Dependencies

```bash
# Core dependencies for LLM module
pip install openai>=1.12.0 loguru tenacity

# Or install from requirements.txt (if available)
pip install -r requirements.txt
```

### 2. Set OpenAI API Key

```bash
# Option 1: Environment variable
export OPENAI_API_KEY='your-openai-api-key-here'

# Option 2: Create .env file
echo "OPENAI_API_KEY=your-openai-api-key-here" > .env
```

### 3. Verify Installation

```bash
# Test Python imports
python -c "from src.llm import OpenAIClient; print('✓ Import successful')"

# Run example script
python examples/test_openai_client.py
```

## Project Structure

```
ssr-repeater/
├── src/
│   └── llm/                          # LLM module
│       ├── __init__.py               # Module exports
│       ├── openai_client.py          # OpenAI client (310 lines)
│       ├── prompt_templates.py       # Prompt templates (380 lines)
│       ├── README.md                 # Module documentation
│       └── IMPLEMENTATION_NOTES.md   # Implementation details
├── examples/
│   └── test_openai_client.py         # Usage examples (270 lines)
├── requirements.txt                   # Python dependencies
└── .env                               # Environment variables (create this)
```

## Module Overview

### OpenAI Client (`src/llm/openai_client.py`)

**Features:**
- ✅ Async/await support for non-blocking I/O
- ✅ Automatic retry logic with exponential backoff
- ✅ Error handling for rate limits and API errors
- ✅ Batch processing for embeddings
- ✅ Context manager support (`async with`)
- ✅ Comprehensive logging with loguru
- ✅ Type hints for better IDE support

**Key Methods:**
- `generate_response()`: Generate text from LLM
- `get_embedding()`: Get embedding for single text
- `batch_embed()`: Get embeddings for multiple texts
- `close()`: Cleanup resources

### Prompt Templates (`src/llm/prompt_templates.py`)

**Available Templates:**
- `SURVEY_PROMPT_TEMPLATE`: Full survey (5 questions)
- `QUICK_SURVEY_TEMPLATE`: Quick survey (4 questions)
- `CONTENT_ANALYSIS_TEMPLATE`: Content analysis
- `PERSONA_GENERATION_TEMPLATE`: Generate personas
- `BATCH_SURVEY_TEMPLATE`: Batch persona survey

**Helper Functions:**
- `format_survey_prompt()`: Format full survey
- `format_quick_survey_prompt()`: Format quick survey
- `format_content_analysis_prompt()`: Format analysis
- `format_persona_generation_prompt()`: Format persona generation
- `format_batch_survey_prompt()`: Format batch survey

## Usage Examples

### Example 1: Basic Survey

```python
import asyncio
from src.llm import OpenAIClient, format_survey_prompt, PERSONA_SYSTEM_MESSAGE

async def main():
    async with OpenAIClient() as client:
        prompt = format_survey_prompt(
            persona_name="Alice",
            age=28,
            occupation="Developer",
            location="SF",
            interests=["Python", "AI", "Web Dev"],
            content_title="Introduction to FastAPI",
            content_description="Modern Python web framework guide",
            key_topics=["FastAPI", "Python", "REST API"],
        )

        response = await client.generate_response(
            prompt=prompt,
            system_message=PERSONA_SYSTEM_MESSAGE,
            temperature=0.7,
            max_tokens=800,
        )

        print(response)

asyncio.run(main())
```

### Example 2: Batch Embeddings

```python
import asyncio
from src.llm import OpenAIClient

async def main():
    async with OpenAIClient() as client:
        texts = [
            "Introduction to React",
            "Python data analysis",
            "Machine learning basics",
        ]

        embeddings = await client.batch_embed(texts)
        print(f"Generated {len(embeddings)} embeddings")
        print(f"Embedding dimension: {len(embeddings[0])}")

asyncio.run(main())
```

### Example 3: Multiple Personas in Parallel

```python
import asyncio
from src.llm import OpenAIClient, format_quick_survey_prompt

async def main():
    async with OpenAIClient() as client:
        personas = [
            {"name": "Alice", "age": 28, "occupation": "Dev", "location": "SF"},
            {"name": "Bob", "age": 35, "occupation": "PM", "location": "NY"},
        ]

        prompts = [
            format_quick_survey_prompt(
                persona_name=p["name"],
                occupation=p["occupation"],
                age=p["age"],
                location=p["location"],
                content_title="Modern Web Development",
                content_description="Guide to web technologies",
            )
            for p in personas
        ]

        # Parallel processing
        responses = await asyncio.gather(
            *[client.generate_response(p) for p in prompts]
        )

        for persona, response in zip(personas, responses):
            print(f"\n{persona['name']}:")
            print(response)

asyncio.run(main())
```

## Configuration

### Environment Variables

Create a `.env` file in the project root:

```bash
# Required
OPENAI_API_KEY=your-openai-api-key-here

# Optional (for future features)
# OPENAI_ORG_ID=your-org-id
# LOG_LEVEL=INFO
```

### Model Configuration

Default models (can be customized):

```python
client = OpenAIClient(
    llm_model="gpt-4o-mini",              # Default: fast, cost-effective
    embedding_model="text-embedding-3-small"  # Default: 1536 dimensions
)

# Or use more powerful models:
client = OpenAIClient(
    llm_model="gpt-4",                    # More capable, slower, expensive
    embedding_model="text-embedding-3-large"  # 3072 dimensions
)
```

## Dependencies

### Required Packages

```txt
openai>=1.12.0          # Official OpenAI Python SDK
loguru>=0.7.0           # Structured logging
tenacity>=8.2.0         # Retry logic with backoff
```

### Optional Packages

```txt
python-dotenv>=1.0.0    # Load .env files
```

### Install All Dependencies

```bash
pip install openai loguru tenacity python-dotenv
```

## Testing

### Run Example Script

```bash
# Set API key first
export OPENAI_API_KEY='your-key'

# Run comprehensive examples
python examples/test_openai_client.py
```

**Expected Output:**
- Example 1: Survey response generation
- Example 2: Quick survey
- Example 3: Content embeddings
- Example 4: Multiple personas in parallel

### Verify Syntax

```bash
# Check Python syntax
python -m py_compile src/llm/*.py
python -m py_compile examples/test_openai_client.py
```

### Import Test

```bash
python -c "from src.llm import OpenAIClient, format_survey_prompt; print('✓ All imports successful')"
```

## Troubleshooting

### Issue: API Key Not Found

**Error:**
```
ValueError: OpenAI API key must be provided or set in OPENAI_API_KEY environment variable
```

**Solution:**
```bash
export OPENAI_API_KEY='your-api-key-here'
```

### Issue: Module Import Error

**Error:**
```
ModuleNotFoundError: No module named 'openai'
```

**Solution:**
```bash
pip install openai loguru tenacity
```

### Issue: Rate Limit Error

**Error:**
```
RateLimitError: Rate limit exceeded
```

**Solutions:**
1. Wait and retry (automatic with built-in retry logic)
2. Reduce batch size: `batch_embed(texts, batch_size=50)`
3. Upgrade OpenAI tier for higher limits

### Issue: Token Limit Exceeded

**Error:**
```
Error: Token limit exceeded
```

**Solutions:**
1. Reduce `max_tokens`: `generate_response(prompt, max_tokens=300)`
2. Shorten prompts
3. Use `QUICK_SURVEY_TEMPLATE` instead of `SURVEY_PROMPT_TEMPLATE`

## Performance Tips

### 1. Use Batch Processing

```python
# Good: Batch processing
embeddings = await client.batch_embed(texts)

# Avoid: Individual calls
embeddings = [await client.get_embedding(t) for t in texts]
```

### 2. Parallel Processing

```python
# Process multiple prompts in parallel
responses = await asyncio.gather(
    *[client.generate_response(p) for p in prompts]
)
```

### 3. Adjust Temperature

```python
# Factual/structured: 0.0-0.3
response = await client.generate_response(prompt, temperature=0.2)

# Balanced: 0.5-0.7
response = await client.generate_response(prompt, temperature=0.6)

# Creative: 0.8-1.0
response = await client.generate_response(prompt, temperature=0.9)
```

### 4. Monitor Token Usage

```bash
# Enable debug logging to see token usage
from loguru import logger
logger.add("openai.log", level="DEBUG")
```

## Cost Estimation

### GPT-4o-mini (Text Generation)

- **Input:** $0.15 / 1M tokens
- **Output:** $0.60 / 1M tokens
- **Typical Survey:** ~500-800 tokens = ~$0.0005 per response

### text-embedding-3-small (Embeddings)

- **Cost:** $0.02 / 1M tokens
- **Typical Embedding:** ~50-100 tokens = ~$0.000002 per embedding

### Example: 100 Personas, 10 Content Items

- **Surveys:** 1,000 responses × $0.0005 = $0.50
- **Embeddings:** 1,000 embeddings × $0.000002 = $0.002
- **Total:** ~$0.50

## Next Steps

1. ✅ Install dependencies
2. ✅ Set API key
3. ✅ Run example script
4. ✅ Review documentation in `src/llm/README.md`
5. ✅ Integrate into your survey pipeline
6. ✅ Monitor usage and costs

## Additional Resources

### Documentation

- **Module README:** `src/llm/README.md`
- **Implementation Notes:** `src/llm/IMPLEMENTATION_NOTES.md`
- **Example Script:** `examples/test_openai_client.py`

### External Links

- [OpenAI API Documentation](https://platform.openai.com/docs)
- [OpenAI Python SDK](https://github.com/openai/openai-python)
- [Loguru Documentation](https://loguru.readthedocs.io/)
- [Tenacity Documentation](https://tenacity.readthedocs.io/)

## Support

For issues or questions:
1. Check this guide
2. Review module README
3. Run example scripts
4. Check OpenAI API status
5. Review implementation notes

## License

MIT License - See project LICENSE file
