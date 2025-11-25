"""Message classes for AI conversations.

Author: udacity
"""

from typing import Optional, Union, List, Dict, Literal

from pydantic import BaseModel

from tooling import ToolCall


class BaseMessage(BaseModel):
    """Base class for all conversation messages."""

    role: str
    content: Optional[str] = ""

    def dict(self) -> Dict:  # pylint: disable=arguments-differ
        return dict(self)


class SystemMessage(BaseMessage):
    """System instruction message for AI conversations."""

    role: Literal["system"] = "system"


class UserMessage(BaseMessage):
    """User input message in AI conversations."""

    role: Literal["user"] = "user"


class ToolMessage(BaseMessage):
    """Tool execution result message in AI conversations."""

    role: Literal["tool"] = "tool"
    tool_call_id: str
    name: str
    content: str = ""


class AIMessage(BaseMessage):
    """AI assistant response message with optional tool calls."""

    role: Literal["assistant"] = "assistant"
    content: Optional[str] = ""
    tool_calls: Optional[List[ToolCall]] = None


AnyMessage = Union[
    SystemMessage,
    UserMessage,
    AIMessage,
    ToolMessage,
]
