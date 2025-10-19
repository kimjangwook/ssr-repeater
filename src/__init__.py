"""
SSR-Repeater: Self-Supervised Reliability Testing for LLM Survey Research

A research framework for testing the reliability of Large Language Models (LLMs)
in survey research through repeated persona-based questioning and statistical analysis.
"""

__version__ = "0.1.0"
__author__ = "Jangwook Kim"

# New primary modules
from src.llm.openai_client import OpenAIClient
from src.survey.simulator import SurveySimulator, SurveyResult
from src.ssr.rater import SSRRater, SSRRating
from src.config import (
    load_config,
    load_personas,
    load_content,
    Config,
)

# Legacy modules (if they exist)
try:
    from src.llm.client import LLMClient as LegacyLLMClient
    from src.survey.generator import PersonaGenerator, SurveyRunner
    from src.ssr.calculator import SSRCalculator
    from src.analysis.analyzer import ResponseAnalyzer
    _legacy_available = True
except ImportError:
    _legacy_available = False

__all__ = [
    # New primary API
    "OpenAIClient",
    "SurveySimulator",
    "SurveyResult",
    "SSRRater",
    "SSRRating",
    "load_config",
    "load_personas",
    "load_content",
    "Config",
]

# Add legacy components if available
if _legacy_available:
    __all__.extend([
        "LegacyLLMClient",
        "PersonaGenerator",
        "SurveyRunner",
        "SSRCalculator",
        "ResponseAnalyzer",
    ])
