"""
Configuration Module for SSR Survey Project

This module handles:
- Environment variable loading
- Configuration management
- JSON data loading for personas and content
- Default configuration values
"""

import os
import json
from pathlib import Path
from typing import Dict, List, Any, Optional
from dataclasses import dataclass
from dotenv import load_dotenv
from loguru import logger


# Load environment variables from .env file
load_dotenv()


@dataclass
class Config:
    """
    Central configuration container for SSR survey project.

    Attributes:
        openai_api_key: OpenAI API key
        llm_model: Model for text generation
        embedding_model: Model for embeddings
        survey_repetitions: Number of times to repeat survey per persona
        survey_temperature: LLM temperature for survey responses
        data_dir: Base data directory path
        results_dir: Results output directory path
    """

    openai_api_key: str
    llm_model: str = "gpt-4o-mini"
    embedding_model: str = "text-embedding-3-small"
    survey_repetitions: int = 3
    survey_temperature: float = 0.7
    data_dir: Path = Path("data")
    results_dir: Path = Path("data/results")

    def __post_init__(self):
        """Validate configuration and ensure directories exist."""
        if not self.openai_api_key:
            raise ValueError(
                "OpenAI API key is required. Set OPENAI_API_KEY environment variable."
            )

        # Ensure directories exist
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.results_dir.mkdir(parents=True, exist_ok=True)

        logger.info(f"Configuration loaded: model={self.llm_model}, repetitions={self.survey_repetitions}")


def load_config() -> Config:
    """
    Load configuration from environment variables.

    Returns:
        Config object with all settings

    Raises:
        ValueError: If required configuration is missing
    """
    return Config(
        openai_api_key=os.getenv("OPENAI_API_KEY", ""),
        llm_model=os.getenv("LLM_MODEL", "gpt-4o-mini"),
        embedding_model=os.getenv("EMBEDDING_MODEL", "text-embedding-3-small"),
        survey_repetitions=int(os.getenv("SURVEY_REPETITIONS", "3")),
        survey_temperature=float(os.getenv("SURVEY_TEMPERATURE", "0.7")),
        data_dir=Path(os.getenv("DATA_DIR", "data")),
        results_dir=Path(os.getenv("RESULTS_DIR", "data/results")),
    )


def load_personas(filepath: str | Path) -> List[Dict[str, Any]]:
    """
    Load personas from a JSON file.

    Expected JSON structure:
    {
        "personas": [
            {
                "id": "persona_001",
                "name": "...",
                "age": 30,
                ...
            },
            ...
        ]
    }

    Args:
        filepath: Path to personas JSON file

    Returns:
        List of persona dictionaries

    Raises:
        FileNotFoundError: If file doesn't exist
        ValueError: If JSON structure is invalid
        json.JSONDecodeError: If file is not valid JSON
    """
    filepath = Path(filepath)

    if not filepath.exists():
        raise FileNotFoundError(f"Personas file not found: {filepath}")

    logger.info(f"Loading personas from {filepath}")

    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)
    except json.JSONDecodeError as e:
        raise ValueError(f"Invalid JSON in personas file: {e}")

    # Validate structure
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object at root, got {type(data).__name__}")

    if "personas" not in data:
        raise ValueError("Personas JSON must have 'personas' key")

    personas = data["personas"]

    if not isinstance(personas, list):
        raise ValueError(f"'personas' must be a list, got {type(personas).__name__}")

    # Validate each persona has required fields
    required_fields = ["id", "name"]
    for i, persona in enumerate(personas):
        if not isinstance(persona, dict):
            raise ValueError(f"Persona at index {i} must be a dictionary")

        for field in required_fields:
            if field not in persona:
                raise ValueError(f"Persona at index {i} missing required field: {field}")

    logger.info(f"Loaded {len(personas)} personas")

    return personas


def load_content(filepath: str | Path) -> List[Dict[str, Any]]:
    """
    Load content items from a JSON file.

    Expected JSON structure:
    {
        "contents": [
            {
                "id": "content_001",
                "title": "...",
                "description": "...",
                ...
            },
            ...
        ],
        "metadata": {...}  # Optional
    }

    Args:
        filepath: Path to content JSON file

    Returns:
        List of content item dictionaries

    Raises:
        FileNotFoundError: If file doesn't exist
        ValueError: If JSON structure is invalid
        json.JSONDecodeError: If file is not valid JSON
    """
    filepath = Path(filepath)

    if not filepath.exists():
        raise FileNotFoundError(f"Content file not found: {filepath}")

    logger.info(f"Loading content from {filepath}")

    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)
    except json.JSONDecodeError as e:
        raise ValueError(f"Invalid JSON in content file: {e}")

    # Validate structure
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object at root, got {type(data).__name__}")

    if "contents" not in data:
        raise ValueError("Content JSON must have 'contents' key")

    contents = data["contents"]

    if not isinstance(contents, list):
        raise ValueError(f"'contents' must be a list, got {type(contents).__name__}")

    # Validate each content has required fields
    required_fields = ["id", "title", "description"]
    for i, content in enumerate(contents):
        if not isinstance(content, dict):
            raise ValueError(f"Content at index {i} must be a dictionary")

        for field in required_fields:
            if field not in content:
                raise ValueError(f"Content at index {i} missing required field: {field}")

    logger.info(f"Loaded {len(contents)} content items")

    return contents


def get_default_personas_path() -> Path:
    """
    Get default path to personas.json file.

    Returns:
        Path to data/personas.json
    """
    config = load_config()
    return config.data_dir / "personas.json"


def get_default_content_path() -> Path:
    """
    Get default path to content.json file.

    Returns:
        Path to data/content.json
    """
    config = load_config()
    return config.data_dir / "content.json"


def save_json(
    data: Dict[str, Any] | List[Any],
    filepath: str | Path,
    indent: int = 2,
    ensure_ascii: bool = False
) -> None:
    """
    Save data to a JSON file with pretty formatting.

    Args:
        data: Data to save (dict or list)
        filepath: Output file path
        indent: JSON indentation spaces (default: 2)
        ensure_ascii: Whether to escape non-ASCII characters (default: False)

    Raises:
        ValueError: If data is not JSON-serializable
        OSError: If file cannot be written
    """
    filepath = Path(filepath)

    # Ensure parent directory exists
    filepath.parent.mkdir(parents=True, exist_ok=True)

    logger.info(f"Saving JSON to {filepath}")

    try:
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=indent, ensure_ascii=ensure_ascii)

        logger.info(f"Successfully saved JSON to {filepath}")

    except (TypeError, ValueError) as e:
        raise ValueError(f"Data is not JSON-serializable: {e}")
    except OSError as e:
        raise OSError(f"Failed to write file {filepath}: {e}")


def load_json(filepath: str | Path) -> Dict[str, Any] | List[Any]:
    """
    Load data from a JSON file.

    Args:
        filepath: Path to JSON file

    Returns:
        Parsed JSON data (dict or list)

    Raises:
        FileNotFoundError: If file doesn't exist
        ValueError: If file is not valid JSON
    """
    filepath = Path(filepath)

    if not filepath.exists():
        raise FileNotFoundError(f"File not found: {filepath}")

    logger.info(f"Loading JSON from {filepath}")

    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)

        logger.info(f"Successfully loaded JSON from {filepath}")
        return data

    except json.JSONDecodeError as e:
        raise ValueError(f"Invalid JSON in file {filepath}: {e}")


# Default configuration instance (lazy-loaded)
_config_instance: Optional[Config] = None


def get_config() -> Config:
    """
    Get global configuration instance (singleton pattern).

    Returns:
        Config instance
    """
    global _config_instance

    if _config_instance is None:
        _config_instance = load_config()

    return _config_instance


# Example usage
if __name__ == "__main__":
    # Configure logger
    logger.add(
        "config.log",
        rotation="10 MB",
        retention="7 days",
        level="DEBUG",
    )

    # Load configuration
    config = get_config()
    print(f"Configuration loaded:")
    print(f"  LLM Model: {config.llm_model}")
    print(f"  Repetitions: {config.survey_repetitions}")
    print(f"  Data directory: {config.data_dir}")

    # Try loading personas and content
    try:
        personas_path = get_default_personas_path()
        if personas_path.exists():
            personas = load_personas(personas_path)
            print(f"\nLoaded {len(personas)} personas")
            print(f"  First persona: {personas[0]['name']} (ID: {personas[0]['id']})")
        else:
            print(f"\nPersonas file not found at {personas_path}")
    except Exception as e:
        print(f"Error loading personas: {e}")

    try:
        content_path = get_default_content_path()
        if content_path.exists():
            contents = load_content(content_path)
            print(f"\nLoaded {len(contents)} content items")
            print(f"  First content: {contents[0]['title']} (ID: {contents[0]['id']})")
        else:
            print(f"\nContent file not found at {content_path}")
    except Exception as e:
        print(f"Error loading content: {e}")
