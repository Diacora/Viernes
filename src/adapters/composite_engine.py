from __future__ import annotations

from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from src.adapters.openjarvis_runner import OpenJarvisEngine, ToolCall

LOCAL_DESKTOP_TOOLS = frozenset(
    {
        "browser_open_url",
        "screen_capture_local",
        "shell_exec",
        "memory_save",
        "memory_search",
        "reminder_create",
        "reminder_update",
        "reminder_delete",
        "reminder_list",
        "reminder_done",
    }
)


class CompositeEngine:
    """Routes each ToolCall.name to its registered OpenJarvisEngine adapter."""

    engine_name = "composite"

    def __init__(self, routes: Mapping[str, OpenJarvisEngine]) -> None:
        if not routes:
            raise ValueError("CompositeEngine requires at least one tool route.")
        cleaned_routes: dict[str, OpenJarvisEngine] = {}
        for tool_name, engine in routes.items():
            name = tool_name.strip()
            if not name:
                raise ValueError("Tool route names must not be empty.")
            cleaned_routes[name] = engine
        self._routes = cleaned_routes

    @classmethod
    def from_registrations(
        cls,
        registrations: Iterable[tuple[Iterable[str], OpenJarvisEngine]],
    ) -> CompositeEngine:
        """Build a CompositeEngine from (tool_names, engine) pairs, rejecting duplicate tools."""
        routes: dict[str, OpenJarvisEngine] = {}
        for tool_names, engine in registrations:
            for raw_name in tool_names:
                name = raw_name.strip()
                if not name:
                    raise ValueError("Tool route names must not be empty.")
                if name in routes:
                    raise ValueError(f"Duplicate tool route registration: '{name}'.")
                routes[name] = engine
        return cls(routes)

    @property
    def registered_tools(self) -> frozenset[str]:
        return frozenset(self._routes.keys())

    def execute(self, tool_call: ToolCall, sandbox_dir: Path) -> dict[str, Any]:
        engine = self._routes.get(tool_call.name)
        if engine is None:
            raise ValueError(f"Unsupported tool for CompositeEngine: {tool_call.name}")
        return engine.execute(tool_call, sandbox_dir)
