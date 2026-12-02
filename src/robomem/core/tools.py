"""Tool specification for the agent.

Tool calls mainly serve the offline QA track and background flush().
The inline path of the closed-loop track does not run multi-turn tool use
(see DESIGN 5.1).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable


@dataclass
class Tool:
    name: str
    description: str
    schema: dict              # JSON schema of parameters
    fn: Callable[..., Any]

    def call(self, **kwargs: Any) -> Any:
        return self.fn(**kwargs)


def to_openai_schema(tools: list[Tool]) -> list[dict]:
    return [
        {
            "type": "function",
            "function": {
                "name": t.name,
                "description": t.description,
                "parameters": t.schema,
            },
        }
        for t in tools
    ]


def to_anthropic_schema(tools: list[Tool]) -> list[dict]:
    return [
        {"name": t.name, "description": t.description, "input_schema": t.schema}
        for t in tools
    ]
