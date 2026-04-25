from __future__ import annotations

import json
import re
from typing import Any


def parse_action(raw_text: str, allowed_tools: set[str]) -> dict[str, Any]:
    text = raw_text.strip()
    if text.startswith("```"):
        text = text.strip("`")
        if text.startswith("json"):
            text = text[4:].strip()

    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON output: {exc}") from exc

    if not isinstance(data, dict):
        raise ValueError("Action output must be a JSON object")

    tool = data.get("tool")
    args = data.get("args", {})
    if not isinstance(tool, str) or not tool:
        raise ValueError("Missing/invalid 'tool' field")
    if tool not in allowed_tools:
        raise ValueError(f"Tool '{tool}' not allowed")
    if not isinstance(args, dict):
        raise ValueError("'args' must be a JSON object")

    return {"tool": tool, "args": args}


def parse_tool_choice(raw_text: str, tool_order: list[str]) -> dict[str, Any]:
    text = raw_text.strip()
    # Prefer explicit number choice: "3" or "Tool: 3"
    number_match = re.search(r"\b(\d{1,2})\b", text)
    if number_match:
        idx = int(number_match.group(1)) - 1
        if 0 <= idx < len(tool_order):
            return {"tool": tool_order[idx], "args": {}}

    # Fallback: pick first mentioned tool name.
    lowered = text.lower()
    for tool in tool_order:
        if tool.lower() in lowered:
            return {"tool": tool, "args": {}}

    raise ValueError("Could not parse constrained tool choice")
