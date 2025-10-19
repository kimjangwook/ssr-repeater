"""
Survey Module

Handles persona generation, survey design, and survey execution for LLM-based
research. Supports multiple question types and repeated survey administration.
"""

from src.survey.simulator import SurveySimulator, SurveyResult

__all__ = [
    "SurveySimulator",
    "SurveyResult",
]
