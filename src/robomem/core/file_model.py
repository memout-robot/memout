"""A Model whose replies come from a file, so a person or an agent can be the policy.

Everything downstream is unchanged: the same prompt builder, the same parser,
the same controller. Only the thing producing the JSON differs. That is the
point -- it separates "is the interface sufficient" from "is this model capable
of using it", which a run against a weak model cannot tell you.

Per call it writes the exact prompt to <dir>/call_NNN/, including every attached
image, and waits for reply.json.
"""

from __future__ import annotations

import base64
import json
import time
from pathlib import Path
from typing import Any

from .model import Model, ModelResponse
from .tools import Tool


class FileModel(Model):
    def __init__(self, exchange_dir: str | Path, timeout_s: float = 7200.0,
                 poll_s: float = 2.0, name: str = "file") -> None:
        self.dir = Path(exchange_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.timeout_s = timeout_s
        self.poll_s = poll_s
        self.name = name
        self.calls = 0

    def _write_prompt(self, call_dir: Path, messages: list[dict]) -> None:
        call_dir.mkdir(parents=True, exist_ok=True)
        lines: list[str] = []
        images = 0
        for msg in messages:
            content = msg["content"]
            lines.append(f"\n===== {msg['role']} =====")
            if isinstance(content, str):
                lines.append(content)
                continue
            for part in content:
                if part.get("type") == "text":
                    lines.append(part["text"])
                elif part.get("type") == "image_url":
                    url = part["image_url"]["url"]
                    payload = url.split(",", 1)[1]
                    name = f"image_{images}.png"
                    (call_dir / name).write_bytes(base64.b64decode(payload))
                    lines.append(f"[image attached: {name}]")
                    images += 1
        (call_dir / "PROMPT.md").write_text("\n".join(lines))

    def generate(self, messages: list[dict], tools: list[Tool] | None = None,
                 **kwargs: Any) -> ModelResponse:
        call_dir = self.dir / f"call_{self.calls:03d}"
        self.calls += 1
        self._write_prompt(call_dir, messages)
        reply = call_dir / "reply.json"
        print(f"    [FileModel] waiting for {reply}", flush=True)

        t0 = time.time()
        while time.time() - t0 < self.timeout_s:
            if reply.exists():
                text = reply.read_text().strip()
                try:
                    json.loads(text)                    # still being written?
                except json.JSONDecodeError:
                    time.sleep(0.3)
                    continue
                return ModelResponse(text=text, latency_s=time.time() - t0)
            time.sleep(self.poll_s)
        raise TimeoutError(f"no reply in {call_dir} after {self.timeout_s:.0f}s")
