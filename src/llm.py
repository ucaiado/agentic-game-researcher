"""LLM wrapper for OpenAI API.

This module provides a clean interface for interacting with OpenAI's chat models,
using the configuration helpers from config.py.

Author: ucaiado, udacity
"""

from typing import Union, List, Optional
from messages import BaseMessage, AIMessage
from tooling import Tool
from config import get_openai_client, DEFAULT_MODEL, TemperatureSetting


class LLM:
    """
    Wrapper for OpenAI chat completion API.

    Simplifies interaction with OpenAI models by handling message formatting,
    tool integration, and response parsing.
    """

    def __init__(
        self,
        model: str = None,
        temperature: float = TemperatureSetting.DEFAULT,
        tools: Optional[list] = None,
        base_url: str = None,
    ):
        """
        Initialize the LLM wrapper.

        Args:
            model: Model name (default: GPT_4O_MINI from config)
            temperature: Temperature setting (default: TemperatureSetting.DEFAULT)
            tools: List of Tool instances
            base_url: Optional base URL (e.g., for Vocareum)
        """
        self.client = get_openai_client(base_url=base_url)
        self.model = model or DEFAULT_MODEL
        self.temperature = temperature
        self.tools = self._format_tools(tools) if tools else None

    def _format_tools(self, tools: list) -> list:
        """
        Format tools for OpenAI API.

        Tools should be Tool instances with a .dict() method.
        """
        return [tool.dict() if isinstance(tool, Tool) else tool for tool in tools]

    def _prepare_messages(self, messages: Union[str, List[BaseMessage]]) -> list:
        """
        Prepare messages for API call.

        Args:
            messages: Either a string or list of Message objects

        Returns:
            List of message dictionaries for OpenAI API
        """
        if isinstance(messages, str):
            return [{"role": "user", "content": messages}]

        return [msg.dict() if hasattr(msg, "dict") else msg for msg in messages]

    def invoke(self, messages: Union[str, List[BaseMessage]]) -> AIMessage:
        """
        Send messages to LLM and get response.

        Args:
            messages: Either a string or list of Message objects

        Returns:
            AIMessage with content and optional tool_calls
        """
        prepared_messages = self._prepare_messages(messages)

        # Build API call parameters
        params = {
            "model": self.model,
            "messages": prepared_messages,
            "temperature": self.temperature,
        }

        if self.tools:
            params["tools"] = self.tools

        # Call OpenAI API
        response = self.client.chat.completions.create(**params)

        # Extract response
        message = response.choices[0].message

        return AIMessage(
            content=message.content,
            role=message.role,
            tool_calls=message.tool_calls if hasattr(message, "tool_calls") else None,
        )
