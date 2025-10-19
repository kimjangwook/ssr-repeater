"""
OpenAI Client Module for SSR Survey Project

This module provides a production-ready OpenAI API client with support for:
- Text generation (GPT models)
- Text embeddings
- Batch embedding processing
- Error handling and retry logic
- Async/await support
"""

import os
from typing import List, Optional, Dict, Any
import asyncio
from openai import AsyncOpenAI, OpenAIError, RateLimitError, APIError
from loguru import logger
from tenacity import (
    retry,
    stop_after_attempt,
    wait_exponential,
    retry_if_exception_type,
)


class OpenAIClient:
    """
    Async OpenAI client for LLM operations.

    Supports text generation and embedding generation with automatic retry logic
    for rate limits and transient errors.

    Attributes:
        api_key: OpenAI API key
        llm_model: Model for text generation (default: gpt-4o-mini)
        embedding_model: Model for embeddings (default: text-embedding-3-small)
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        llm_model: str = "gpt-4o-mini",
        embedding_model: str = "text-embedding-3-small",
    ) -> None:
        """
        Initialize OpenAI client.

        Args:
            api_key: OpenAI API key. If None, reads from OPENAI_API_KEY env var
            llm_model: Model name for text generation
            embedding_model: Model name for embeddings

        Raises:
            ValueError: If API key is not provided and not in environment
        """
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        if not self.api_key:
            raise ValueError(
                "OpenAI API key must be provided or set in OPENAI_API_KEY environment variable"
            )

        self.llm_model = llm_model
        self.embedding_model = embedding_model

        # Initialize async client
        self.client = AsyncOpenAI(api_key=self.api_key)

        logger.info(
            f"OpenAI client initialized with LLM model: {llm_model}, "
            f"Embedding model: {embedding_model}"
        )

    @retry(
        retry=retry_if_exception_type((RateLimitError, APIError)),
        wait=wait_exponential(multiplier=1, min=2, max=10),
        stop=stop_after_attempt(3),
        reraise=True,
    )
    async def generate_response(
        self,
        prompt: str,
        temperature: float = 0.7,
        max_tokens: int = 500,
        system_message: Optional[str] = None,
        **kwargs: Any,
    ) -> str:
        """
        Generate text response from OpenAI LLM.

        Automatically retries on rate limits and transient errors with exponential backoff.

        Args:
            prompt: User prompt text
            temperature: Sampling temperature (0.0-2.0). Higher = more random
            max_tokens: Maximum tokens to generate
            system_message: Optional system message for context
            **kwargs: Additional parameters to pass to OpenAI API

        Returns:
            Generated text response

        Raises:
            OpenAIError: If API call fails after retries
            ValueError: If prompt is empty
        """
        if not prompt or not prompt.strip():
            raise ValueError("Prompt cannot be empty")

        messages = []
        if system_message:
            messages.append({"role": "system", "content": system_message})
        messages.append({"role": "user", "content": prompt})

        try:
            logger.debug(
                f"Generating response with model={self.llm_model}, "
                f"temperature={temperature}, max_tokens={max_tokens}"
            )

            response = await self.client.chat.completions.create(
                model=self.llm_model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                **kwargs,
            )

            generated_text = response.choices[0].message.content

            logger.info(
                f"Generated response: {len(generated_text)} characters, "
                f"tokens used: {response.usage.total_tokens}"
            )

            return generated_text

        except RateLimitError as e:
            logger.warning(f"Rate limit error: {e}. Retrying with backoff...")
            raise
        except APIError as e:
            logger.error(f"OpenAI API error: {e}. Retrying...")
            raise
        except OpenAIError as e:
            logger.error(f"OpenAI error: {e}")
            raise
        except Exception as e:
            logger.error(f"Unexpected error in generate_response: {e}")
            raise

    @retry(
        retry=retry_if_exception_type((RateLimitError, APIError)),
        wait=wait_exponential(multiplier=1, min=2, max=10),
        stop=stop_after_attempt(3),
        reraise=True,
    )
    async def get_embedding(
        self,
        text: str,
        **kwargs: Any,
    ) -> List[float]:
        """
        Generate embedding vector for a single text.

        Automatically retries on rate limits and transient errors with exponential backoff.

        Args:
            text: Text to embed
            **kwargs: Additional parameters to pass to OpenAI API

        Returns:
            Embedding vector as list of floats

        Raises:
            OpenAIError: If API call fails after retries
            ValueError: If text is empty
        """
        if not text or not text.strip():
            raise ValueError("Text cannot be empty")

        try:
            logger.debug(f"Generating embedding with model={self.embedding_model}")

            response = await self.client.embeddings.create(
                model=self.embedding_model,
                input=text,
                **kwargs,
            )

            embedding = response.data[0].embedding

            logger.info(
                f"Generated embedding: dimension={len(embedding)}, "
                f"tokens used: {response.usage.total_tokens}"
            )

            return embedding

        except RateLimitError as e:
            logger.warning(f"Rate limit error: {e}. Retrying with backoff...")
            raise
        except APIError as e:
            logger.error(f"OpenAI API error: {e}. Retrying...")
            raise
        except OpenAIError as e:
            logger.error(f"OpenAI error: {e}")
            raise
        except Exception as e:
            logger.error(f"Unexpected error in get_embedding: {e}")
            raise

    async def batch_embed(
        self,
        texts: List[str],
        batch_size: int = 100,
        **kwargs: Any,
    ) -> List[List[float]]:
        """
        Generate embeddings for multiple texts in batches.

        Processes texts in batches to avoid rate limits and memory issues.
        Uses asyncio.gather for parallel processing within batches.

        Args:
            texts: List of texts to embed
            batch_size: Number of texts to process per batch
            **kwargs: Additional parameters to pass to OpenAI API

        Returns:
            List of embedding vectors

        Raises:
            ValueError: If texts list is empty
            OpenAIError: If API calls fail after retries
        """
        if not texts:
            raise ValueError("Texts list cannot be empty")

        # Remove empty texts
        valid_texts = [t for t in texts if t and t.strip()]
        if not valid_texts:
            raise ValueError("No valid texts to embed (all empty)")

        logger.info(f"Starting batch embedding for {len(valid_texts)} texts")

        embeddings: List[List[float]] = []

        # Process in batches
        for i in range(0, len(valid_texts), batch_size):
            batch = valid_texts[i:i + batch_size]
            logger.debug(f"Processing batch {i//batch_size + 1}: {len(batch)} texts")

            try:
                # Create embeddings in parallel for current batch
                batch_embeddings = await asyncio.gather(
                    *[self.get_embedding(text, **kwargs) for text in batch]
                )
                embeddings.extend(batch_embeddings)

                logger.info(
                    f"Batch {i//batch_size + 1} completed: "
                    f"{len(embeddings)}/{len(valid_texts)} total"
                )

            except Exception as e:
                logger.error(f"Error in batch {i//batch_size + 1}: {e}")
                raise

        logger.info(f"Batch embedding completed: {len(embeddings)} embeddings generated")
        return embeddings

    async def close(self) -> None:
        """
        Close the OpenAI client and cleanup resources.

        Call this when done using the client to properly cleanup.
        """
        await self.client.close()
        logger.info("OpenAI client closed")

    async def __aenter__(self):
        """Async context manager entry."""
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """Async context manager exit."""
        await self.close()


# Example usage
async def main():
    """Example usage of OpenAIClient."""
    # Initialize client
    client = OpenAIClient()

    try:
        # Generate text response
        response = await client.generate_response(
            prompt="Explain what is LLM in one sentence.",
            temperature=0.5,
            max_tokens=100,
        )
        print(f"Response: {response}")

        # Generate single embedding
        embedding = await client.get_embedding(
            text="This is a sample text for embedding"
        )
        print(f"Embedding dimension: {len(embedding)}")

        # Batch embeddings
        texts = [
            "First text to embed",
            "Second text to embed",
            "Third text to embed",
        ]
        embeddings = await client.batch_embed(texts)
        print(f"Generated {len(embeddings)} embeddings")

    finally:
        await client.close()


if __name__ == "__main__":
    # Configure logger
    logger.add(
        "openai_client.log",
        rotation="10 MB",
        retention="7 days",
        level="DEBUG",
    )

    # Run example
    asyncio.run(main())
