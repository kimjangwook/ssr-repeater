"""
SSR Rater Module

Implements a convenient wrapper around the SSR rating methodology with
automatic prompt generation and simplified API.

This module provides:
- SSRRater: Convenience wrapper with auto-prompt generation
- SSRRating: Alias for SSRResult with backward compatibility
"""

from typing import Dict, Any
from loguru import logger

from src.ssr.rating import SSRRater as BaseSSRRater, SSRResult
from src.ssr.anchor import RETURN_INTENT_ANCHORS


# Alias for backward compatibility
SSRRating = SSRResult


class SSRRater:
    """
    Simplified SSR Rater with automatic prompt generation.
    
    This is a convenience wrapper around the base SSRRater that automatically
    generates prompts from persona and content attributes.
    """
    
    def __init__(
        self,
        client: Any,
        temperature: float = 1.0,
        cache_anchors: bool = True,
    ):
        """
        Initialize SSR Rater.
        
        Args:
            client: OpenAI client instance
            temperature: Softmax temperature (affects probability distribution)
            cache_anchors: Whether to pre-compute anchor embeddings
        """
        self.client = client
        self.temperature = temperature
        
        # Initialize base rater
        self.base_rater = BaseSSRRater(
            openai_client=client,  # Pass the OpenAIClient wrapper
            anchors=RETURN_INTENT_ANCHORS,
            embedding_model=client.embedding_model,
            llm_model=client.llm_model,
            temperature=temperature,
        )
        
        # Cache anchors if requested
        self._cache_anchors = cache_anchors
        self._anchors_initialized = False
    
    def _build_prompt(self, persona: Dict[str, Any], content: Dict[str, Any]) -> str:
        """Build prompt template from persona and content."""
        persona_context = self._build_persona_context(persona)
        content_summary = self._build_content_summary(content)
        
        prompt = f"""You are {persona.get('name', 'a user')}, {persona.get('occupation', 'a professional')}.

{persona_context}

You just read a blog post with the following details:

Title: {content.get('title', 'Untitled')}
Description: {content.get('description', 'No description')}
{content_summary}

Please write a few sentences (2-3) expressing your thoughts about whether you would return to this blog, subscribe to updates, or share it with others. Consider how relevant and valuable this content is to your work, interests, and goals.

Respond naturally from your persona's perspective, expressing your genuine level of interest and likelihood of returning."""
        
        return prompt
    
    def _build_persona_context(self, persona: Dict[str, Any]) -> str:
        """Build rich context string from persona attributes."""
        context_parts = []
        
        if "age" in persona:
            context_parts.append(f"Age: {persona['age']}")
        
        if "location" in persona:
            context_parts.append(f"Location: {persona['location']}")
        
        if "interests" in persona and isinstance(persona["interests"], list):
            interests = ", ".join(persona["interests"][:5])
            context_parts.append(f"Interests: {interests}")
        
        if "goals" in persona and isinstance(persona["goals"], list):
            goals = "; ".join(persona["goals"][:3])
            context_parts.append(f"Goals: {goals}")
        
        if "pain_points" in persona and isinstance(persona["pain_points"], list):
            pain_points = "; ".join(persona["pain_points"][:3])
            context_parts.append(f"Pain points: {pain_points}")
        
        return "\n".join(context_parts)
    
    def _build_content_summary(self, content: Dict[str, Any]) -> str:
        """Build summary string from content attributes."""
        summary_parts = []
        
        if "key_topics" in content and isinstance(content["key_topics"], list):
            topics = ", ".join(content["key_topics"])
            summary_parts.append(f"Key topics: {topics}")
        
        if "category" in content:
            summary_parts.append(f"Category: {content['category']}")
        
        if "difficulty_level" in content:
            summary_parts.append(f"Difficulty: {content['difficulty_level']}")
        
        if "estimated_reading_time" in content:
            summary_parts.append(f"Reading time: {content['estimated_reading_time']}")
        
        if summary_parts:
            return "\n" + "\n".join(summary_parts)
        return ""
    
    async def rate(
        self,
        persona: Dict[str, Any],
        content: Dict[str, Any],
        **kwargs: Any,
    ) -> SSRResult:
        """
        Rate persona × content combination.

        Args:
            persona: Persona dictionary
            content: Content dictionary
            **kwargs: Additional parameters (ignored for compatibility)

        Returns:
            SSRResult with rating information
        """
        # Initialize anchors on first call if caching is enabled
        if self._cache_anchors and not self._anchors_initialized:
            await self.base_rater.initialize_anchors()
            self._anchors_initialized = True

        logger.info(
            f"Rating persona={persona.get('id')}, content={content.get('id')}"
        )

        # Build prompt
        prompt = self._build_prompt(persona, content)

        # Evaluate using base rater
        result = await self.base_rater.evaluate(
            persona=persona,
            content=content,
            prompt_template=prompt,
            metadata={
                "persona_id": persona.get("id"),
                "content_id": content.get("id"),
            }
        )

        return result
    
    async def close(self) -> None:
        """Close the rater (for compatibility)."""
        pass
    
    async def __aenter__(self):
        """Async context manager entry."""
        return self
    
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """Async context manager exit."""
        await self.close()


__all__ = ["SSRRater", "SSRRating"]
