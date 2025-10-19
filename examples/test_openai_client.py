"""
Example script demonstrating OpenAI Client usage for SSR Survey Project

This script shows how to:
1. Initialize the OpenAI client
2. Generate persona-based survey responses
3. Generate embeddings for content
4. Use batch processing for multiple personas

Requirements:
- Set OPENAI_API_KEY environment variable
- Install dependencies: openai, loguru, tenacity
"""

import asyncio
import json
import os
from pathlib import Path
import sys

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.llm import (
    OpenAIClient,
    format_survey_prompt,
    format_quick_survey_prompt,
    PERSONA_SYSTEM_MESSAGE,
)
from loguru import logger


async def example_survey_generation():
    """Example: Generate survey response for a single persona."""
    print("\n" + "="*80)
    print("EXAMPLE 1: Survey Response Generation")
    print("="*80 + "\n")

    # Initialize client
    async with OpenAIClient() as client:
        # Define persona
        persona = {
            "name": "Sarah Chen",
            "age": 32,
            "occupation": "Senior Product Manager",
            "location": "Seattle, WA",
            "interests": ["AI/ML", "Product Strategy", "User Research", "Data Analytics"],
        }

        # Define content to evaluate
        content = {
            "title": "Building AI-Powered Product Features: A PM's Guide",
            "description": "A comprehensive guide for product managers on integrating AI/ML capabilities into products",
            "key_topics": ["AI Integration", "Product Management", "User Experience", "Ethics"],
        }

        # Format prompt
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

        # Generate response
        print("Generating survey response...")
        response = await client.generate_response(
            prompt=prompt,
            system_message=PERSONA_SYSTEM_MESSAGE,
            temperature=0.7,
            max_tokens=800,
        )

        print("\nGenerated Response:")
        print("-" * 80)
        print(response)
        print("-" * 80)

        # Try to parse JSON
        try:
            parsed = json.loads(response)
            print("\nParsed Survey Results:")
            print(f"  Relevance: {parsed.get('relevance', {}).get('score', 'N/A')}/5")
            print(f"  Clarity: {parsed.get('clarity', {}).get('score', 'N/A')}/5")
            print(f"  Value: {parsed.get('value', {}).get('score', 'N/A')}/5")
            print(f"  Likelihood to Read: {parsed.get('likelihood_to_read', {}).get('score', 'N/A')}/5")
        except json.JSONDecodeError:
            print("\nNote: Response is not valid JSON, but that's okay for testing")


async def example_quick_survey():
    """Example: Quick survey evaluation."""
    print("\n" + "="*80)
    print("EXAMPLE 2: Quick Survey")
    print("="*80 + "\n")

    async with OpenAIClient() as client:
        # Quick survey for a different persona
        prompt = format_quick_survey_prompt(
            persona_name="Mike Rodriguez",
            occupation="Junior Developer",
            age=24,
            location="Austin, TX",
            content_title="Advanced TypeScript Patterns",
            content_description="Deep dive into advanced TypeScript features and design patterns",
        )

        print("Generating quick survey response...")
        response = await client.generate_response(
            prompt=prompt,
            temperature=0.5,
            max_tokens=400,
        )

        print("\nQuick Survey Response:")
        print("-" * 80)
        print(response)
        print("-" * 80)


async def example_embeddings():
    """Example: Generate embeddings for content."""
    print("\n" + "="*80)
    print("EXAMPLE 3: Content Embeddings")
    print("="*80 + "\n")

    async with OpenAIClient() as client:
        # Sample content descriptions
        contents = [
            "Introduction to React Hooks and functional components",
            "Machine Learning fundamentals for beginners",
            "Advanced SQL optimization techniques for large databases",
            "UI/UX design principles for mobile applications",
        ]

        print(f"Generating embeddings for {len(contents)} content items...")

        # Generate embeddings
        embeddings = await client.batch_embed(contents, batch_size=2)

        print(f"\nGenerated {len(embeddings)} embeddings")
        print(f"Embedding dimension: {len(embeddings[0])}")

        # Calculate similarity (simple dot product)
        def cosine_similarity(v1, v2):
            dot_product = sum(a * b for a, b in zip(v1, v2))
            mag1 = sum(a * a for a in v1) ** 0.5
            mag2 = sum(b * b for b in v2) ** 0.5
            return dot_product / (mag1 * mag2)

        print("\nSimilarity Matrix:")
        print("-" * 80)
        for i, content1 in enumerate(contents):
            similarities = []
            for j, content2 in enumerate(contents):
                sim = cosine_similarity(embeddings[i], embeddings[j])
                similarities.append(f"{sim:.3f}")
            print(f"{i+1}. {content1[:40]:40s} | {' | '.join(similarities)}")
        print("-" * 80)


async def example_multiple_personas():
    """Example: Survey multiple personas in parallel."""
    print("\n" + "="*80)
    print("EXAMPLE 4: Multiple Personas (Parallel)")
    print("="*80 + "\n")

    async with OpenAIClient() as client:
        # Define multiple personas
        personas = [
            {
                "name": "Emma Watson",
                "age": 28,
                "occupation": "UX Designer",
                "location": "San Francisco, CA",
                "interests": ["Design Systems", "Accessibility", "User Research"],
            },
            {
                "name": "David Park",
                "age": 35,
                "occupation": "DevOps Engineer",
                "location": "Boston, MA",
                "interests": ["Kubernetes", "CI/CD", "Cloud Architecture"],
            },
        ]

        content = {
            "title": "Design Systems for Modern Web Applications",
            "description": "Building scalable design systems with React and Tailwind CSS",
            "key_topics": ["Design Systems", "React", "Tailwind CSS", "Component Libraries"],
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

        print(f"Generating responses for {len(personas)} personas in parallel...")

        # Generate responses in parallel
        responses = await asyncio.gather(
            *[
                client.generate_response(prompt=p, temperature=0.7, max_tokens=400)
                for p in prompts
            ]
        )

        # Display results
        for persona, response in zip(personas, responses):
            print(f"\n{persona['name']} ({persona['occupation']}):")
            print("-" * 80)
            print(response[:300] + "..." if len(response) > 300 else response)
            print("-" * 80)


async def main():
    """Run all examples."""
    print("\n" + "="*80)
    print("OpenAI Client Examples for SSR Survey Project")
    print("="*80)

    # Check API key
    if not os.getenv("OPENAI_API_KEY"):
        print("\nERROR: OPENAI_API_KEY environment variable not set!")
        print("Please set it before running this script:")
        print("  export OPENAI_API_KEY='your-api-key-here'")
        return

    try:
        # Run examples
        await example_survey_generation()
        await example_quick_survey()
        await example_embeddings()
        await example_multiple_personas()

        print("\n" + "="*80)
        print("All examples completed successfully!")
        print("="*80 + "\n")

    except Exception as e:
        logger.error(f"Error running examples: {e}")
        raise


if __name__ == "__main__":
    # Configure logger
    logger.remove()  # Remove default handler
    logger.add(
        sys.stderr,
        format="<green>{time:HH:mm:ss}</green> | <level>{level: <8}</level> | <level>{message}</level>",
        level="INFO",
    )

    # Run examples
    asyncio.run(main())
