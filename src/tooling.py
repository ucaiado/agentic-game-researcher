"""Tool creation and schema generation for AI function calling.

Author: udacity
"""

import inspect
import datetime
from typing import (
    Any,
    Callable,
    Dict,
    Literal,
    Optional,
    Union,
    TypeAlias,
    get_type_hints,
    get_origin,
    get_args,
)
from functools import wraps
from openai.types.chat.chat_completion_message_tool_call import (
    ChatCompletionMessageToolCall,
)


# Type alias for OpenAI's tool call implementation
ToolCall: TypeAlias = ChatCompletionMessageToolCall


class Tool:
    """
    Represents an AI tool with automatic schema generation for function calling.

    This class wraps a Python function and generates the necessary schema
    for OpenAI's function calling API, including type inference from annotations.
    """

    def __init__(
        self,
        func: Callable,
        name: Optional[str] = None,
        description: Optional[str] = None,
    ):
        self.func = func
        self.name = name or func.__name__
        self.description = description or inspect.getdoc(func)
        self.signature = inspect.signature(func, eval_str=True)
        self.type_hints = get_type_hints(func)

        self.parameters = [
            self._build_param_schema(key, param)
            for key, param in self.signature.parameters.items()
        ]

    def _build_param_schema(self, name: str, param: inspect.Parameter):
        param_type = self.type_hints.get(name, str)
        schema = self._infer_json_schema_type(param_type)
        return {
            "name": name,
            "schema": schema,
            "required": param.default == inspect.Parameter.empty,
        }

    def _infer_json_schema_type(self, typ: Any) -> Dict[str, Any]:
        origin = get_origin(typ)

        # Handle Literal (enums)
        if origin is Literal:
            return {"type": "string", "enum": list(get_args(typ))}

        # Handle Optional[T]
        if origin is Union:
            args = get_args(typ)
            non_none = [arg for arg in args if arg is not type(None)]
            if len(non_none) == 1:
                return self._infer_json_schema_type(non_none[0])
            return {"type": "string"}  # fallback

        # Handle collections
        if origin is list:
            return {
                "type": "array",
                "items": self._infer_json_schema_type(
                    get_args(typ)[0] if get_args(typ) else str
                ),
            }

        if origin is dict:
            return {
                "type": "object",
                "additionalProperties": self._infer_json_schema_type(
                    get_args(typ)[1] if get_args(typ) else str
                ),
            }

        # Primitive mappings
        mapping = {
            str: "string",
            int: "integer",
            float: "number",
            bool: "boolean",
            datetime.date: "string",
            datetime.datetime: "string",
        }

        return {"type": mapping.get(typ, "string")}

    def dict(self) -> Dict[str, Any]:
        """Generate OpenAI function calling schema dictionary."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": {
                    "type": "object",
                    "properties": {
                        param["name"]: param["schema"] for param in self.parameters
                    },
                    "required": [
                        param["name"] for param in self.parameters if param["required"]
                    ],
                    "additionalProperties": False,
                },
            },
        }

    def __call__(self, *args, **kwargs):
        return self.func(*args, **kwargs)

    def __repr__(self):
        return f"<Tool name={self.name} params={[p['name'] for p in self.parameters]}>"

    @classmethod
    def from_func(cls, func: Callable):
        """Create a Tool instance from a function."""
        return cls(func)


def tool(func=None, *, name: str = None, description: str = None):
    """
    Decorator to convert a function into a Tool with optional name and description.

    Can be used with or without arguments:
        @tool
        def my_function(): ...

        @tool(name="custom_name", description="Custom description")
        def my_function(): ...

    Args:
        func: The function to wrap (when used without parentheses)
        name: Optional custom name for the tool
        description: Optional custom description for the tool

    Returns:
        Tool instance or decorator function
    """

    def wrapper(f):
        @wraps(f)
        def wrapped(*args, **kwargs):
            return f(*args, **kwargs)

        return Tool(f, name=name, description=description)

    # @tool ou @tool(name="foo")
    return wrapper(func) if func else wrapper
