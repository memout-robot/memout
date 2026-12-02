"""Normalising the pixel coordinates a vision model reports.

Models do not agree on what a pixel coordinate means. Qwen-VL reports positions
normalised to [0, 1000] regardless of the image it was given, so on a 256x256
frame it answers 428 for a column that is really 110. Reading that as a raw
pixel puts every target off the image, and reading a raw-pixel model's answer as
normalised collapses everything into the top-left corner. Both fail quietly.

Measured on the SwingXtimes frame in tests/data, asking
qwen3-vl-30b-a3b-instruct for objects and their (col,row):

    red cube    (428, 260) -> (110, 67)   true (113, 64)
    button      (578, 260) -> (148, 67)   true (151, 67)
    right pad   (310, 290) -> ( 79, 74)   true ( 83, 83)

So the convention is per model, and it has to be declared rather than guessed.
`auto` infers it from the values themselves, which is safe only because the two
conventions differ by a factor of four here; a model that is told the image size
and answers in pixels near 1000 would need it pinned.
"""

from __future__ import annotations

NORMALISED_MAX = 1000.0

# What each model family means by a coordinate.
CONVENTIONS = {
    "qwen": "normalised_1000",
    "gpt": "pixels",
    "claude": "pixels",
    "gemini": "normalised_1000",
}


def convention_for(model_id: str) -> str:
    name = (model_id or "").lower()
    for prefix, convention in CONVENTIONS.items():
        if name.startswith(prefix):
            return convention
    return "auto"


def to_pixels(col: float, row: float, image_size: int,
              convention: str = "auto") -> tuple[float, float]:
    """Map a model's reported coordinate onto the frame it was shown."""
    if convention == "auto":
        # Anything past the frame cannot be a pixel, so it must be normalised.
        convention = ("normalised_1000"
                      if max(col, row) > image_size else "pixels")
    if convention == "normalised_1000":
        return col / NORMALISED_MAX * image_size, row / NORMALISED_MAX * image_size
    if convention == "pixels":
        return float(col), float(row)
    raise ValueError(f"unknown coordinate convention: {convention!r}")


def in_frame(col: float, row: float, image_size: int) -> bool:
    return 0 <= col < image_size and 0 <= row < image_size
