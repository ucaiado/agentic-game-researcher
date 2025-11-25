"""
Configuration module for the UdaPlay project.

Author: ucaiado
"""

import os
from enum import Enum
from openai import OpenAI
from dotenv import load_dotenv


def get_openai_api_key(dotenv_path: str = "/app/.env") -> str:
    """Load and validate OpenAI API key from environment variables."""
    load_dotenv(dotenv_path)
    api_key = os.getenv("OPENAI_API_KEY")

    if not api_key:
        raise ValueError(
            "OPENAI_API_KEY not found in environment variables. "
            "Please create a .env file with your API key."
        )

    return api_key


class OpenAIConfs(str, Enum):
    """Available OpenAI models for the project.

    Attributes:
        GPT_35_TURBO: Default model - fast and cost-effective for most tasks
        GPT_4: More capable model for complex reasoning (if available)
        GPT_4_MINI: Balanced speed and capability (if available)
        EMBEDDING: Model for generating embeddings (used in RoutingAgent)
    """

    GPT_35_TURBO = "gpt-3.5-turbo"
    GPT_4 = "gpt-4"
    GPT_4_MINI = "gpt-4.1-mini"
    GPT_4O_MINI = "gpt-4o-mini"
    EMBEDDING = "text-embedding-3-large"
    EMBEDDING_SMALL = "text-embedding-3-small"
    URL = "https://openai.vocareum.com/v1"


# Default model for the project
DEFAULT_MODEL = OpenAIConfs.GPT_4O_MINI


def get_openai_client(base_url=None):
    """
    Create and return an OpenAI client instance.

    Args:
        base_url: Optional base URL for the OpenAI API.
                  If None, uses the default OpenAI endpoint.
                  Use "https://openai.vocareum.com/v1" for Vocareum.

    Returns:
        OpenAI: Configured OpenAI client instance.

    Example:
        >>> client = get_openai_client()
        >>> # For Vocareum:
        >>> client = get_openai_client(base_url="https://openai.vocareum.com/v1")
    """
    api_key = os.getenv("OPENAI_API_KEY")

    if not api_key:
        raise ValueError(
            "OPENAI_API_KEY not found in environment variables. "
            "Please create a .env file with your API key."
        )

    if base_url:
        return OpenAI(base_url=base_url, api_key=api_key)
    else:
        return OpenAI(api_key=api_key)


# Temperature settings for different task types
class TemperatureSetting:
    """Recommended temperature settings for different task types."""

    DETERMINISTIC = 0.0  # For evaluation, validation, consistent outputs
    BALANCED = 0.5  # For general tasks
    CREATIVE = 1.0  # For creative content generation
    DEFAULT = 0.3  # Default for UdaPlay


# Project constants
MAX_EVALUATION_ITERATIONS = 10
DEFAULT_EMBEDDING_MODEL = OpenAIConfs.EMBEDDING_SMALL
