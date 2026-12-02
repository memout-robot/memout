"""Explicit, comparable episode-memory conditions."""

from __future__ import annotations

import json
from enum import Enum
from pathlib import Path

import numpy as np

from ..core.memory import MemoryStore
from ..core.skill import CanonicalEvent
from ..core.types import MemoryPayload, Observation
from ..perception.contact_sheet import (
    render_adaptive_contact_sheet,
    render_contact_sheet,
)


class MemoryMode(str, Enum):
    NO_MEMORY = "no_memory"
    SYMBOLIC_MEMORY = "symbolic_memory"
    SYMBOLIC_VISUAL_MEMORY = "symbolic_visual_memory"


class EpisodeHistory(MemoryStore):
    """Count-preserving canonical events plus an optional visual contact sheet.

    ``sheet_layout`` chooses between the fixed 6x4 sheet (``"fixed"``, shared
    with RoboMME) and a sheet that tiles only the frames that exist
    (``"adaptive"``).  ``text_style`` chooses between the full canonical JSON
    (``"full"``) and one short line per event (``"compact"``).
    """

    def __init__(
        self,
        mode: MemoryMode | str,
        *,
        sheet_layout: str = "fixed",
        sheet_max_width: int = 1536,
        text_style: str = "full",
    ) -> None:
        self.mode = MemoryMode(mode)
        layout = str(sheet_layout).strip().lower()
        if layout not in ("fixed", "adaptive"):
            raise ValueError("sheet_layout must be 'fixed' or 'adaptive'")
        style = str(text_style).strip().lower()
        if style not in ("full", "compact"):
            raise ValueError("text_style must be 'full' or 'compact'")
        if int(sheet_max_width) <= 0:
            raise ValueError("sheet_max_width must be positive")
        self.sheet_layout = layout
        self.sheet_max_width = int(sheet_max_width)
        self.text_style = style
        self._events: list[CanonicalEvent] = []
        self._frames: list[np.ndarray] = []
        self._points: list[tuple[int, int] | None] = []

    def record(
        self,
        event: CanonicalEvent,
        rendered_frame: np.ndarray | None,
        point: tuple[int, int] | None = None,
    ) -> None:
        if not isinstance(event, CanonicalEvent):
            raise TypeError("EpisodeHistory.record needs a CanonicalEvent")
        self._events.append(event)
        if rendered_frame is not None:
            frame = np.asarray(rendered_frame)
            if frame.ndim != 3 or frame.shape[2] != 3:
                raise ValueError("memory frames must be HxWx3 RGB")
            self._frames.append(frame.copy())
            if point is None and event.target is not None:
                point = event.target.point
            self._points.append(None if point is None else (int(point[0]), int(point[1])))

    def write(self, obs: Observation) -> None:
        raise TypeError("EpisodeHistory accepts history only through record(event, frame)")

    def read(self, query: str | None = None) -> MemoryPayload:
        meta = {
            "mode": self.mode.value,
            "event_count": len(self._events),
            "frame_count": len(self._frames),
        }
        if self.mode is MemoryMode.NO_MEMORY:
            return MemoryPayload(meta=meta)

        if self.text_style == "compact":
            text = "\n".join(event.render_compact() for event in self._events) or None
        else:
            text = "\n".join(event.render() for event in self._events) or None
        images = None
        if self.mode is MemoryMode.SYMBOLIC_VISUAL_MEMORY and self._frames:
            if self.sheet_layout == "adaptive":
                images = [
                    render_adaptive_contact_sheet(
                        self._frames,
                        max_width=self.sheet_max_width,
                        points=self._points,
                    )
                ]
            else:
                images = [render_contact_sheet(self._frames)]
        return MemoryPayload(text=text, images=images, meta=meta)

    def reset(self) -> None:
        self._events.clear()
        self._frames.clear()
        self._points.clear()

    def snapshot(self, path: str | Path) -> None:
        output = Path(path)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(
            json.dumps([event.to_dict() for event in self._events], indent=2),
            encoding="utf-8",
        )
