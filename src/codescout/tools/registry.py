"""In-memory registry for CodeScout tools."""

from __future__ import annotations

import re
from typing import Any

from codescout.tools.base import BaseTool

_TOOL_NAME_PATTERN = re.compile(r"^[a-zA-Z0-9_-]+$")


class ToolRegistrationError(ValueError):
    """Raised when registering an invalid or duplicate tool."""


class ToolNotFoundError(KeyError):
    """Raised when looking up a tool name that is not registered."""


class ToolRegistry:
    """Central registry for discovering, validating, and resolving tools."""

    def __init__(self) -> None:
        self._tools: dict[str, BaseTool] = {}

    def register(self, tool: BaseTool, *, replace: bool = False) -> None:
        """Register a tool instance under its declared name."""
        if not isinstance(tool, BaseTool):
            raise ToolRegistrationError("Registered object must inherit from BaseTool")

        raw_name = getattr(tool, "name", "")
        if not isinstance(raw_name, str) or not raw_name.strip():
            raise ToolRegistrationError("Tool must define a non-empty 'name'")
        if not _TOOL_NAME_PATTERN.fullmatch(raw_name):
            raise ToolRegistrationError(
                f"Tool name '{raw_name}' contains invalid characters; "
                "use only letters, digits, '_' or '-'"
            )

        raw_desc = getattr(tool, "description", "")
        if not isinstance(raw_desc, str) or not raw_desc.strip():
            raise ToolRegistrationError(f"Tool '{raw_name}' must define a non-empty 'description'")

        if raw_name in self._tools and not replace:
            raise ToolRegistrationError(f"Tool '{raw_name}' is already registered")
        self._tools[raw_name] = tool

    def unregister(self, name: str) -> None:
        """Remove a registered tool by name."""
        if name not in self._tools:
            raise ToolNotFoundError(f"Tool '{name}' is not registered")
        del self._tools[name]

    def get(self, name: str) -> BaseTool:
        """Retrieve a registered tool by name."""
        try:
            return self._tools[name]
        except KeyError as exc:
            raise ToolNotFoundError(f"Tool '{name}' is not registered") from exc

    def has(self, name: str) -> bool:
        """Check whether a tool name is registered."""
        return name in self._tools

    def list_names(self) -> list[str]:
        """Return sorted names of all registered tools."""
        return sorted(self._tools.keys())

    def describe_all(self) -> list[dict[str, Any]]:
        """Return planner-ready descriptors for all registered tools."""
        return [self._tools[name].describe() for name in self.list_names()]

    def __contains__(self, name: str) -> bool:
        return self.has(name)

    def __len__(self) -> int:
        return len(self._tools)
