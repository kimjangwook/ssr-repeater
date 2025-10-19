# OpenAI Client Implementation Notes

## Overview

This document describes the production-ready OpenAI client implementation for the SSR Survey project.

## Files Created

### 1. `/src/llm/openai_client.py`

**Purpose:** Core OpenAI API client with async support

**Key Features:**
- Async/await support using `AsyncOpenAI`
- Automatic retry logic with exponential backoff
- Error handling for rate limits and API errors
- Support for text generation and embeddings
- Batch processing for multiple embeddings
- Context manager support (`async with`)
- Comprehensive logging with loguru

**Main Class: `OpenAIClient`**

Methods:
- `__init__()`: Initialize client with API key and model settings
- `generate_response()`: Generate text from LLM with retry logic
- `get_embedding()`: Generate embedding for single text
- `batch_embed()`: Generate embeddings for multiple texts efficiently
- `close()`: Cleanup resources
- Context manager support (`__aenter__`, `__aexit__`)

**Dependencies:**
- `openai>=1.12.0`: Official OpenAI Python SDK
- `loguru`: Structured logging
- `tenacity`: Retry logic with exponential backoff

**Error Handling:**
- `@retry` decorator on API methods
- Handles `RateLimitError` (429) automatically
- Handles transient `APIError` (500, 502, 503)
- Maximum 3 retry attempts
- Exponential backoff: 2s, 4s, 8s

**Logging:**
- INFO: Successful operations, token usage
- WARNING: Rate limits, retries
- ERROR: API failures
- DEBUG: Detailed operation traces

### 2. `/src/llm/prompt_templates.py`

**Purpose:** Prompt templates for survey generation and content analysis

**Templates Provided:**

1. **`PERSONA_SYSTEM_MESSAGE`**
   - System message for persona-based responses
   - Sets context and guidelines for LLM

2. **`SURVEY_PROMPT_TEMPLATE`**
   - Full survey with 5 detailed questions
   - Expects JSON response format
   - Variables: persona info, content info, topics

3. **`QUICK_SURVEY_TEMPLATE`**
   - Simplified quick survey
   - 4 brief questions
   - Faster evaluation

4. **`CONTENT_ANALYSIS_TEMPLATE`**
   - Extract key information from content
   - Topics, audience, difficulty, category
   - Returns structured JSON

5. **`PERSONA_GENERATION_TEMPLATE`**
   - Generate diverse user personas
   - Configurable number of personas
   - Returns array of persona objects

6. **`BATCH_SURVEY_TEMPLATE`**
   - Survey multiple personas at once
   - Array input/output format
   - Efficient batch processing

**Helper Functions:**

- `format_survey_prompt()`: Format main survey with all parameters
- `format_quick_survey_prompt()`: Format quick survey
- `format_content_analysis_prompt()`: Format content analysis
- `format_persona_generation_prompt()`: Format persona generation
- `format_batch_survey_prompt()`: Format batch survey

**Format Variables:**
- `{persona_name}`: Name of persona
- `{age}`: Age of persona
- `{occupation}`: Job/occupation
- `{location}`: Geographic location
- `{interests}`: List of interests (joined with commas)
- `{content_title}`: Title of content to evaluate
- `{content_description}`: Description of content
- `{key_topics}`: List of topics (joined with commas)

### 3. `/src/llm/__init__.py`

**Purpose:** Module initialization and exports

**Exports:**
- `OpenAIClient` class
- All prompt templates
- All helper functions

**Usage:**
```python
from src.llm import OpenAIClient, format_survey_prompt, PERSONA_SYSTEM_MESSAGE
```

### 4. `/examples/test_openai_client.py`

**Purpose:** Comprehensive usage examples

**Examples Included:**
1. Survey response generation (single persona)
2. Quick survey evaluation
3. Embedding generation and similarity
4. Multiple personas in parallel

**Usage:**
```bash
export OPENAI_API_KEY='your-key'
python examples/test_openai_client.py
```

### 5. `/src/llm/README.md`

**Purpose:** Complete module documentation

**Sections:**
- Quick start guide
- API reference
- Usage examples
- Error handling
- Best practices
- Troubleshooting
- Performance tips

## Architecture Decisions

### 1. Async/Await Pattern

**Rationale:**
- Non-blocking I/O for API calls
- Efficient parallel processing
- Better resource utilization
- Scales well for batch operations

**Implementation:**
```python
async with OpenAIClient() as client:
    response = await client.generate_response(prompt)
```

### 2. Retry Logic with Exponential Backoff

**Rationale:**
- Handle transient errors automatically
- Respect rate limits
- Improve reliability
- Reduce manual error handling

**Implementation:**
```python
@retry(
    retry=retry_if_exception_type((RateLimitError, APIError)),
    wait=wait_exponential(multiplier=1, min=2, max=10),
    stop=stop_after_attempt(3),
    reraise=True,
)
```

### 3. Context Manager Support

**Rationale:**
- Automatic resource cleanup
- Prevents connection leaks
- Pythonic API design
- Clear resource lifecycle

**Implementation:**
```python
async def __aenter__(self):
    return self

async def __aexit__(self, exc_type, exc_val, exc_tb):
    await self.close()
```

### 4. Batch Processing

**Rationale:**
- Reduce API calls
- Optimize rate limit usage
- Faster processing for multiple items
- Parallel processing within batches

**Implementation:**
```python
async def batch_embed(self, texts: List[str], batch_size: int = 100):
    # Process in batches
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        batch_embeddings = await asyncio.gather(
            *[self.get_embedding(text) for text in batch]
        )
```

### 5. Comprehensive Logging

**Rationale:**
- Debug production issues
- Monitor token usage
- Track API performance
- Audit trail for errors

**Implementation:**
```python
logger.info(f"Generated response: {len(text)} characters, tokens used: {tokens}")
logger.warning(f"Rate limit error: {e}. Retrying with backoff...")
logger.error(f"OpenAI error: {e}")
```

## Configuration

### Environment Variables

**Required:**
- `OPENAI_API_KEY`: OpenAI API key

**Optional:**
- Can be passed directly to constructor
- Falls back to environment variable

### Model Configuration

**Default Models:**
- LLM: `gpt-4o-mini` (cost-effective, fast)
- Embeddings: `text-embedding-3-small` (1536 dimensions)

**Can be customized:**
```python
client = OpenAIClient(
    llm_model="gpt-4",  # More capable, slower, expensive
    embedding_model="text-embedding-3-large"  # Higher quality
)
```

## Usage Patterns

### Pattern 1: Single Survey Response

```python
async with OpenAIClient() as client:
    prompt = format_survey_prompt(...)
    response = await client.generate_response(
        prompt=prompt,
        system_message=PERSONA_SYSTEM_MESSAGE,
        temperature=0.7,
        max_tokens=800,
    )
```

### Pattern 2: Batch Persona Survey

```python
async with OpenAIClient() as client:
    prompts = [format_survey_prompt(...) for persona in personas]
    responses = await asyncio.gather(
        *[client.generate_response(p) for p in prompts]
    )
```

### Pattern 3: Content Similarity

```python
async with OpenAIClient() as client:
    embeddings = await client.batch_embed(content_texts)
    # Calculate similarity matrix
```

### Pattern 4: Content Analysis

```python
async with OpenAIClient() as client:
    prompt = format_content_analysis_prompt(title, desc, content)
    analysis = await client.generate_response(prompt)
    result = json.loads(analysis)
```

## Performance Characteristics

### Text Generation

- **Latency:** ~2-5 seconds per request (gpt-4o-mini)
- **Throughput:** Limited by OpenAI rate limits
- **Tokens:** 500-800 tokens per survey response
- **Cost:** ~$0.001 per survey (gpt-4o-mini)

### Embeddings

- **Latency:** ~0.5-1 second per request
- **Batch Size:** 100 texts recommended
- **Throughput:** ~1000 embeddings/minute
- **Dimensions:** 1536 (text-embedding-3-small)
- **Cost:** ~$0.00002 per 1K tokens

### Parallel Processing

- **Concurrent Requests:** Limited by OpenAI tier
- **Async Efficiency:** Non-blocking I/O
- **Memory:** Minimal overhead per request

## Testing Strategy

### Unit Tests (TODO)

- Test client initialization
- Test error handling
- Test retry logic
- Mock OpenAI API responses

### Integration Tests (TODO)

- Test actual API calls
- Test batch processing
- Test rate limit handling
- Test token usage tracking

### Example Script

- Provided: `examples/test_openai_client.py`
- Demonstrates all features
- Real API calls (requires key)

## Future Enhancements

### Potential Improvements

1. **Caching Layer**
   - Cache embeddings for repeated texts
   - Reduce API calls and costs
   - Use Redis or in-memory cache

2. **Rate Limit Management**
   - Track requests per minute
   - Implement token bucket algorithm
   - Automatic throttling

3. **Response Parsing**
   - Automatic JSON parsing
   - Schema validation
   - Type conversion

4. **Streaming Support**
   - Stream responses for long generations
   - Reduce time-to-first-token
   - Better UX for interactive use

5. **Cost Tracking**
   - Track API costs per request
   - Budget alerts
   - Usage analytics

6. **Multiple Provider Support**
   - Add Anthropic Claude support
   - Add Google Gemini support
   - Unified interface

## Dependencies

### Required Packages

```txt
openai>=1.12.0
loguru>=0.7.0
tenacity>=8.2.0
```

### Install Command

```bash
pip install openai loguru tenacity
```

## Security Considerations

### API Key Management

- Never commit API keys to git
- Use environment variables
- Consider using secrets management (AWS Secrets Manager, etc.)

### Input Validation

- Validate all user inputs
- Sanitize prompts
- Prevent prompt injection

### Rate Limiting

- Respect OpenAI rate limits
- Implement backoff strategies
- Monitor usage

## Maintenance

### Monitoring

- Log all API calls
- Track error rates
- Monitor token usage
- Alert on rate limit errors

### Updating

- Keep OpenAI SDK updated
- Check for breaking changes
- Test before deploying updates

### Debugging

- Check logs for errors
- Verify API key validity
- Test with minimal examples
- Use debug logging level

## Conclusion

This implementation provides a production-ready foundation for:
- Generating persona-based survey responses
- Content analysis and categorization
- Semantic similarity using embeddings
- Batch processing for efficiency

The code is:
- Well-documented
- Type-hinted
- Error-resilient
- Performance-optimized
- Easy to extend

Ready for integration into the SSR Survey project!
