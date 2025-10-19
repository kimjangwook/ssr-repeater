"""
LLM Module

Provides client interfaces and utilities for interacting with Large Language Models,
primarily focused on OpenAI's API for survey generation and response collection.
"""

from src.llm.openai_client import OpenAIClient
from src.llm.prompt_templates import (
    # System messages
    PERSONA_SYSTEM_MESSAGE,
    # Main templates
    SURVEY_PROMPT_TEMPLATE,
    QUICK_SURVEY_TEMPLATE,
    CONTENT_ANALYSIS_TEMPLATE,
    PERSONA_GENERATION_TEMPLATE,
    BATCH_SURVEY_TEMPLATE,
    # Helper functions
    format_survey_prompt,
    format_quick_survey_prompt,
    format_content_analysis_prompt,
    format_persona_generation_prompt,
    format_batch_survey_prompt,
)

__all__ = [
    # Client
    "OpenAIClient",
    # System messages
    "PERSONA_SYSTEM_MESSAGE",
    # Templates
    "SURVEY_PROMPT_TEMPLATE",
    "QUICK_SURVEY_TEMPLATE",
    "CONTENT_ANALYSIS_TEMPLATE",
    "PERSONA_GENERATION_TEMPLATE",
    "BATCH_SURVEY_TEMPLATE",
    # Functions
    "format_survey_prompt",
    "format_quick_survey_prompt",
    "format_content_analysis_prompt",
    "format_persona_generation_prompt",
    "format_batch_survey_prompt",
]
