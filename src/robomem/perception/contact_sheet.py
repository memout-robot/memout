"""Shared sparse visual-history rendering for every benchmark."""

from __future__ import annotations

import math

import cv2 as cv
import numpy as np


def render_contact_sheet(
    frames,
    cols: int = 6,
    rows: int = 4,
) -> np.ndarray:
    """Render uniformly sampled RGB frames in time order with source indices."""
    if not frames:
        raise ValueError("contact sheet needs at least one frame")
    if cols <= 0 or rows <= 0:
        raise ValueError("contact sheet rows and columns must be positive")

    arrays = [np.asarray(frame) for frame in frames]
    shape = arrays[0].shape
    if len(shape) != 3 or shape[2] != 3:
        raise ValueError(f"contact sheet frames must be HxWx3 RGB, got {shape}")
    if any(frame.shape != shape for frame in arrays):
        raise ValueError("contact sheet frames must all have the same shape")

    indices = np.linspace(0, len(arrays) - 1, cols * rows).astype(int)
    tiles: list[np.ndarray] = []
    for index in indices:
        image = cv.cvtColor(arrays[int(index)], cv.COLOR_RGB2BGR).copy()
        for colour, thickness in (((0, 0, 0), 4), ((255, 255, 255), 2)):
            cv.putText(
                image,
                str(int(index)),
                (5, 20),
                cv.FONT_HERSHEY_SIMPLEX,
                0.6,
                colour,
                thickness,
            )
        tiles.append(image)

    grid = np.vstack(
        [np.hstack(tiles[row * cols : (row + 1) * cols]) for row in range(rows)]
    )
    return cv.cvtColor(grid, cv.COLOR_BGR2RGB)


def render_adaptive_contact_sheet(
    frames,
    *,
    cols: int = 6,
    max_width: int = 1536,
    points=None,
) -> np.ndarray:
    """Tile only the frames that exist, in order, with no repeated sampling.

    ``render_contact_sheet`` always emits a 6x4 grid and repeats frames when
    fewer than 24 exist, which costs the same image tokens on every call. This
    variant uses ``ceil(n / cols)`` rows, scales the whole sheet to at most
    ``max_width`` pixels wide, and can mark the pixel the planner pointed at
    in each frame (``points[i]`` is ``(row, col)`` or ``None``).
    """

    if not frames:
        raise ValueError("contact sheet needs at least one frame")
    if cols <= 0:
        raise ValueError("contact sheet columns must be positive")
    if max_width <= 0:
        raise ValueError("max_width must be positive")
    arrays = [np.asarray(frame) for frame in frames]
    shape = arrays[0].shape
    if len(shape) != 3 or shape[2] != 3:
        raise ValueError(f"contact sheet frames must be HxWx3 RGB, got {shape}")
    if any(frame.shape != shape for frame in arrays):
        raise ValueError("contact sheet frames must all have the same shape")
    marks = list(points or [])
    if marks and len(marks) != len(arrays):
        raise ValueError("points must have one entry per frame")

    count = len(arrays)
    columns = min(cols, count)
    rows = int(math.ceil(count / columns))
    height, width = shape[:2]
    tiles: list[np.ndarray] = []
    for index, frame in enumerate(arrays):
        image = cv.cvtColor(np.ascontiguousarray(frame, dtype=np.uint8), cv.COLOR_RGB2BGR).copy()
        for colour, thickness in (((0, 0, 0), 4), ((255, 255, 255), 2)):
            cv.putText(image, str(index), (5, 20), cv.FONT_HERSHEY_SIMPLEX, 0.6, colour, thickness)
        mark = marks[index] if marks else None
        if mark is not None:
            row, col = int(mark[0]), int(mark[1])
            if 0 <= row < height and 0 <= col < width:
                radius = max(4, min(height, width) // 24)
                cv.circle(image, (col, row), radius + 2, (255, 255, 255), 3)
                cv.circle(image, (col, row), radius + 2, (230, 110, 0), 1)
        tiles.append(image)
    blank = np.zeros_like(tiles[0])
    while len(tiles) % columns:
        tiles.append(blank.copy())
    grid = np.vstack(
        [np.hstack(tiles[row * columns : (row + 1) * columns]) for row in range(rows)]
    )
    if grid.shape[1] > max_width:
        scale = max_width / float(grid.shape[1])
        grid = cv.resize(
            grid,
            (max_width, max(1, int(round(grid.shape[0] * scale)))),
            interpolation=cv.INTER_AREA,
        )
    return cv.cvtColor(grid, cv.COLOR_BGR2RGB)
