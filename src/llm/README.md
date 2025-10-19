# LLM Module

Production-ready OpenAI client and prompt templates for the SSR Survey Project.

## Overview

This module provides:
- **OpenAI Client**: Async client for text generation and embeddings
- **Prompt Templates**: Pre-built templates for survey generation and content analysis
- **Error Handling**: Automatic retry logic with exponential backoff
- **Batch Processing**: Efficient batch operations for multiple requests

## Installation

### Required Dependencies

```bash
pip install openai>=1.12.0 loguru tenacity
```

### Environment Setup

Set your OpenAI API key:

```bash
export OPENAI_API_KEY='your-api-key-here'
```

Or create a `.env` file:

```
OPENAI_API_KEY=your-api-key-here
```

## Quick Start

### 1. Initialize Client

```python
import asyncio
from src.llm import OpenAIClient

async def main():
    # Initialize with default models
    async with OpenAIClient() as client:
        # Use client here
        pass

asyncio.run(main())
```

### 2. Generate Survey Response

```python
from src.llm import OpenAIClient, format_survey_prompt, PERSONA_SYSTEM_MESSAGE

async def generate_survey():
    async with OpenAIClient() as client:
        # Format prompt
        prompt = format_survey_prompt(
            persona_name="Alice Johnson",
            age=28,
            occupation="Frontend Developer",
            location="San Francisco, CA",
            interests=["React", "TypeScript", "UI/UX"],
            content_title="Introduction to Next.js 14",
            content_description="Complete guide to Next.js App Router",
            key_topics=["Next.js", "React", "Server Components"],
        )

        # Generate response
        response = await client.generate_response(
            prompt=prompt,
            system_message=PERSONA_SYSTEM_MESSAGE,
            temperature=0.7,
            max_tokens=800,
        )

        print(response)
```

### 3. Generate Embeddings

```python
async def generate_embeddings():
    async with OpenAIClient() as client:
        # Single embedding
        embedding = await client.get_embedding("Sample text")
        print(f"Dimension: {len(embedding)}")

        # Batch embeddings
        texts = ["Text 1", "Text 2", "Text 3"]
        embeddings = await client.batch_embed(texts)
        print(f"Generated {len(embeddings)} embeddings")
```

## API Reference

### OpenAIClient

Main client for OpenAI API operations.

#### Constructor

```python
OpenAIClient(
    api_key: Optional[str] = None,
    llm_model: str = "gpt-4o-mini",
    embedding_model: str = "text-embedding-3-small",
)
```

**Parameters:**
- `api_key`: OpenAI API key (defaults to `OPENAI_API_KEY` env var)
- `llm_model`: Model for text generation
- `embedding_model`: Model for embeddings

#### Methods

##### `generate_response()`

Generate text response from LLM.

```python
async def generate_response(
    prompt: str,
    temperature: float = 0.7,
    max_tokens: int = 500,
    system_message: Optional[str] = None,
    **kwargs: Any,
) -> str
```

**Parameters:**
- `prompt`: User prompt text
- `temperature`: Sampling temperature (0.0-2.0)
- `max_tokens`: Maximum tokens to generate
- `system_message`: Optional system message for context
- `**kwargs`: Additional OpenAI API parameters

**Returns:** Generated text string

**Raises:**
- `ValueError`: If prompt is empty
- `OpenAIError`: If API call fails after retries

##### `get_embedding()`

Generate embedding vector for a single text.

```python
async def get_embedding(
    text: str,
    **kwargs: Any,
) -> List[float]
```

**Parameters:**
- `text`: Text to embed
- `**kwargs`: Additional OpenAI API parameters

**Returns:** Embedding vector (list of floats)

**Raises:**
- `ValueError`: If text is empty
- `OpenAIError`: If API call fails after retries

##### `batch_embed()`

Generate embeddings for multiple texts.

```python
async def batch_embed(
    texts: List[str],
    batch_size: int = 100,
    **kwargs: Any,
) -> List[List[float]]
```

**Parameters:**
- `texts`: List of texts to embed
- `batch_size`: Number of texts per batch
- `**kwargs`: Additional OpenAI API parameters

**Returns:** List of embedding vectors

**Raises:**
- `ValueError`: If texts list is empty
- `OpenAIError`: If API calls fail after retries

### Prompt Templates

Pre-built templates for common operations.

#### Available Templates

1. **`SURVEY_PROMPT_TEMPLATE`**: Full survey with detailed questions
2. **`QUICK_SURVEY_TEMPLATE`**: Simplified quick survey
3. **`CONTENT_ANALYSIS_TEMPLATE`**: Content analysis and extraction
4. **`PERSONA_GENERATION_TEMPLATE`**: Generate user personas
5. **`BATCH_SURVEY_TEMPLATE`**: Survey multiple personas

#### Helper Functions

##### `format_survey_prompt()`

Format the main survey prompt.

```python
def format_survey_prompt(
    persona_name: str,
    age: int,
    occupation: str,
    location: str,
    interests: List[str],
    content_title: str,
    content_description: str,
    key_topics: List[str],
) -> str
```

##### `format_quick_survey_prompt()`

Format quick survey prompt.

```python
def format_quick_survey_prompt(
    persona_name: str,
    occupation: str,
    age: int,
    location: str,
    content_title: str,
    content_description: str,
) -> str
```

##### `format_content_analysis_prompt()`

Format content analysis prompt.

```python
def format_content_analysis_prompt(
    title: str,
    description: str,
    content: str,
) -> str
```

##### `format_persona_generation_prompt()`

Format persona generation prompt.

```python
def format_persona_generation_prompt(
    num_personas: int = 5
) -> str
```

##### `format_batch_survey_prompt()`

Format batch survey prompt.

```python
def format_batch_survey_prompt(
    content_title: str,
    content_description: str,
    key_topics: List[str],
    personas: List[Dict[str, any]],
) -> str
```

## Usage Examples

### Example 1: Complete Survey Workflow

```python
import asyncio
import json
from src.llm import OpenAIClient, format_survey_prompt, PERSONA_SYSTEM_MESSAGE

async def complete_survey_workflow():
    async with OpenAIClient() as client:
        # Define persona
        persona = {
            "name": "Sarah Chen",
            "age": 32,
            "occupation": "Product Manager",
            "location": "Seattle, WA",
            "interests": ["AI/ML", "Product Strategy", "User Research"],
        }

        # Define content
        content = {
            "title": "AI-Powered Product Features",
            "description": "Guide for PMs on integrating AI",
            "key_topics": ["AI", "Product Management", "UX"],
        }

        # Generate prompt
        prompt = format_survey_prompt(
            persona_name=persona["name"],
            age=persona["age"],
            occupation=persona["occupation"],
            location=persona["location"],
            interests=persona["interests"],
            content_title=content["title"],
            content_description=content["description"],
            key_topics=content["key_topics"],
        )

        # Get response
        response = await client.generate_response(
            prompt=prompt,
            system_message=PERSONA_SYSTEM_MESSAGE,
            temperature=0.7,
            max_tokens=800,
        )

        # Parse JSON response
        result = json.loads(response)
        print(f"Relevance: {result['relevance']['score']}/5")
        print(f"Clarity: {result['clarity']['score']}/5")
        print(f"Value: {result['value']['score']}/5")

asyncio.run(complete_survey_workflow())
```

### Example 2: Batch Processing Multiple Personas

```python
import asyncio
from src.llm import OpenAIClient, format_quick_survey_prompt

async def batch_survey_personas():
    async with OpenAIClient() as client:
        personas = [
            {"name": "Alice", "age": 28, "occupation": "Developer", "location": "SF"},
            {"name": "Bob", "age": 35, "occupation": "Designer", "location": "NY"},
            {"name": "Carol", "age": 42, "occupation": "Manager", "location": "LA"},
        ]

        content = {
            "title": "Modern Web Development",
            "description": "Guide to modern web technologies",
        }

        # Generate prompts
        prompts = [
            format_quick_survey_prompt(
                persona_name=p["name"],
                occupation=p["occupation"],
                age=p["age"],
                location=p["location"],
                content_title=content["title"],
                content_description=content["description"],
            )
            for p in personas
        ]

        # Process in parallel
        responses = await asyncio.gather(
            *[client.generate_response(p, temperature=0.7) for p in prompts]
        )

        # Display results
        for persona, response in zip(personas, responses):
            print(f"\n{persona['name']} ({persona['occupation']}):")
            print(response)

asyncio.run(batch_survey_personas())
```

### Example 3: Content Similarity Analysis

```python
import asyncio
from src.llm import OpenAIClient

async def analyze_content_similarity():
    async with OpenAIClient() as client:
        contents = [
            "Introduction to React Hooks",
            "Machine Learning fundamentals",
            "Advanced TypeScript patterns",
            "React state management guide",
        ]

        # Generate embeddings
        embeddings = await client.batch_embed(contents)

        # Calculate cosine similarity
        def cosine_similarity(v1, v2):
            dot = sum(a * b for a, b in zip(v1, v2))
            mag1 = sum(a * a for a in v1) ** 0.5
            mag2 = sum(b * b for b in v2) ** 0.5
            return dot / (mag1 * mag2)

        # Find most similar pair
        max_sim = 0
        pair = None
        for i in range(len(contents)):
            for j in range(i + 1, len(contents)):
                sim = cosine_similarity(embeddings[i], embeddings[j])
                if sim > max_sim:
                    max_sim = sim
                    pair = (i, j)

        print(f"Most similar: '{contents[pair[0]]}' and '{contents[pair[1]]}'")
        print(f"Similarity: {max_sim:.3f}")

asyncio.run(analyze_content_similarity())
```

## Error Handling

The client includes automatic retry logic for:
- Rate limit errors (429)
- Transient API errors (500, 502, 503)

**Retry Strategy:**
- Exponential backoff: 2s, 4s, 8s
- Maximum 3 attempts
- Automatic retry on transient errors

**Example:**

```python
from openai import OpenAIError

async def safe_generation():
    async with OpenAIClient() as client:
        try:
            response = await client.generate_response("Your prompt")
            return response
        except OpenAIError as e:
            print(f"API error after retries: {e}")
            # Handle error appropriately
        except Exception as e:
            print(f"Unexpected error: {e}")
            # Handle other errors
```

## Logging

The module uses `loguru` for structured logging.

**Log Levels:**
- `INFO`: Successful operations, token usage
- `WARNING`: Rate limits, retries
- `ERROR`: API errors, failures
- `DEBUG`: Detailed operation info

**Configure Logging:**

```python
from loguru import logger

# Add file logging
logger.add(
    "openai_client.log",
    rotation="10 MB",
    retention="7 days",
    level="INFO",
)

# Remove default handler
logger.remove()

# Add custom handler
logger.add(
    sys.stderr,
    format="<green>{time:HH:mm:ss}</green> | <level>{message}</level>",
    level="DEBUG",
)
```

## Best Practices

### 1. Use Context Manager

Always use `async with` to ensure proper cleanup:

```python
async with OpenAIClient() as client:
    # Your code here
    pass
# Client automatically closed
```

### 2. Batch When Possible

For multiple operations, use batch methods:

```python
# Good: Batch processing
embeddings = await client.batch_embed(texts)

# Avoid: Individual calls in loop
embeddings = [await client.get_embedding(text) for text in texts]
```

### 3. Handle Errors Gracefully

```python
try:
    response = await client.generate_response(prompt)
except ValueError as e:
    # Handle invalid input
    logger.error(f"Invalid input: {e}")
except OpenAIError as e:
    # Handle API errors
    logger.error(f"API error: {e}")
```

### 4. Monitor Token Usage

```python
# Logs automatically include token usage
# Check logs for: "tokens used: X"
```

### 5. Adjust Temperature for Use Case

- **Creative content** (0.7-1.0): More varied responses
- **Factual responses** (0.3-0.5): More consistent, focused
- **Structured output** (0.0-0.3): Most deterministic

## Testing

Run the example script:

```bash
# Set API key
export OPENAI_API_KEY='your-api-key'

# Run examples
python examples/test_openai_client.py
```

## Troubleshooting

### Issue: API Key Not Found

**Error:** `ValueError: OpenAI API key must be provided...`

**Solution:**
```bash
export OPENAI_API_KEY='your-api-key-here'
```

### Issue: Rate Limit Errors

**Error:** `RateLimitError: Rate limit exceeded`

**Solution:**
- Reduce batch size: `batch_embed(texts, batch_size=50)`
- Add delays between batches
- Upgrade OpenAI tier

### Issue: Token Limit Exceeded

**Error:** `Token limit exceeded`

**Solution:**
- Reduce `max_tokens` parameter
- Shorten prompts
- Split into multiple requests

### Issue: Import Errors

**Error:** `ModuleNotFoundError: No module named 'openai'`

**Solution:**
```bash
pip install openai>=1.12.0 loguru tenacity
```

## Performance Tips

1. **Parallel Processing**: Use `asyncio.gather()` for concurrent requests
2. **Batch Size**: Optimize batch size based on rate limits (default: 100)
3. **Connection Pooling**: Client reuses connections automatically
4. **Caching**: Cache embeddings for repeated texts

## License

MIT License - See project LICENSE file

## Support

For issues or questions:
1. Check this README
2. Review example scripts in `/examples`
3. Check OpenAI API documentation
4. Review project issues on GitHub
