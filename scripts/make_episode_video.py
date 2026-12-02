"""Render a model-driven episode as an annotated video.

    python scripts/make_episode_video.py runs/model/qwen_seed0_video

Each decision shows the frame the model was looking at, where it chose to point,
what it said it saw, and what the arm then did. A history panel keeps every
earlier target on screen, because the interesting thing about a run that makes
no progress is not any single command but the pattern across them -- the same
few pixels, revisited.

Motion frames, when the run captured them, play between decisions so the arm is
seen moving rather than teleporting.

Encoded as H.264 in yuv420p with the index moved to the front. OpenCV's default
mp4v writes MPEG-4 Part 2, which produces a file that is a valid .mp4 and that
Chromium-based viewers -- VS Code's preview among them -- refuse to decode, so
the video looks broken rather than looking like a codec mismatch.
"""

from __future__ import annotations

import argparse
import json
import textwrap
from pathlib import Path

import cv2 as cv
import numpy as np

W, H = 1280, 720
BG = (22, 22, 26)
FG = (235, 235, 240)
DIM = (150, 150, 160)
ACCENT = (80, 200, 255)       # BGR: amber for the current target
PAST = (110, 110, 200)
OK = (120, 220, 130)
BAD = (110, 110, 240)
FONT = cv.FONT_HERSHEY_SIMPLEX
VIEW = 440                     # upscaled camera size
IMAGE_SIZE = 256


def put(canvas, text, x, y, scale=0.5, colour=FG, thick=1):
    cv.putText(canvas, text, (x, y), FONT, scale, colour, thick, cv.LINE_AA)
    return y


def block(canvas, text, x, y, width=46, scale=0.46, colour=FG, lh=19):
    for line in textwrap.wrap(text, width) or [""]:
        put(canvas, line, x, y, scale, colour)
        y += lh
    return y


def upscale(path: Path, size: int = VIEW):
    img = cv.imread(str(path))
    if img is None:
        return np.full((size, size, 3), 40, dtype=np.uint8)
    return cv.resize(img, (size, size), interpolation=cv.INTER_NEAREST)


def crosshair(canvas, ox, oy, col, row, size=VIEW, colour=ACCENT, r=13):
    x = int(ox + col / IMAGE_SIZE * size)
    y = int(oy + row / IMAGE_SIZE * size)
    cv.circle(canvas, (x, y), r, colour, 2, cv.LINE_AA)
    cv.line(canvas, (x - r - 7, y), (x - 4, y), colour, 1, cv.LINE_AA)
    cv.line(canvas, (x + 4, y), (x + r + 7, y), colour, 1, cv.LINE_AA)
    cv.line(canvas, (x, y - r - 7), (x, y - 4), colour, 1, cv.LINE_AA)
    cv.line(canvas, (x, y + 4), (x, y + r + 7), colour, 1, cv.LINE_AA)


def history_panel(canvas, ox, oy, size, rows, upto):
    """Every target so far on one small map, so a loop is visible as a loop."""
    cv.rectangle(canvas, (ox, oy), (ox + size, oy + size), (60, 60, 68), 1)
    put(canvas, "targets so far", ox, oy - 8, 0.42, DIM)
    pts = [(r["pixel"][0], r["pixel"][1]) for r in rows[:upto + 1]
           if r.get("pixel") and r["pixel"][0] is not None]
    for j, (c, r_) in enumerate(pts):
        x = int(ox + c / IMAGE_SIZE * size)
        y = int(oy + r_ / IMAGE_SIZE * size)
        last = j == len(pts) - 1
        cv.circle(canvas, (x, y), 5 if last else 3, ACCENT if last else PAST,
                  -1 if last else 1, cv.LINE_AA)
        if j:
            px = int(ox + pts[j - 1][0] / IMAGE_SIZE * size)
            py = int(oy + pts[j - 1][1] / IMAGE_SIZE * size)
            cv.line(canvas, (px, py), (x, y), (70, 70, 90), 1, cv.LINE_AA)
    return len(pts)


def timeline(canvas, ox, oy, width, rows, i):
    """One tick per decision, so position within the episode is always visible."""
    n = len(rows)
    step = max(3, width // max(1, n))
    for j, r in enumerate(rows):
        x = ox + j * step
        colour = (BAD if r.get("parse_error") else
                  OK if r.get("success") else
                  ACCENT if j == i else (85, 85, 100))
        h = 18 if j == i else 11
        cv.rectangle(canvas, (x, oy), (x + step - 2, oy + h), colour, -1)
    put(canvas, f"decision {i + 1} of {n}", ox, oy + 38, 0.42, DIM)


def compose(run: Path, rows, i, motion_img=None, moving=False):
    row = rows[i]
    canvas = np.full((H, W, 3), BG, dtype=np.uint8)

    step_dir = run / f"step_{row['i']:03d}"
    base = (cv.resize(motion_img, (VIEW, VIEW), interpolation=cv.INTER_NEAREST)
            if motion_img is not None else upscale(step_dir / "base.png"))
    canvas[60:60 + VIEW, 24:24 + VIEW] = base
    put(canvas, "base camera", 24, 50, 0.45, DIM)

    wrist = upscale(step_dir / "wrist.png", 200)
    canvas[60:260, 24 + VIEW + 20:24 + VIEW + 220] = wrist
    put(canvas, "wrist", 24 + VIEW + 20, 50, 0.45, DIM)

    if row.get("pixel") and row["pixel"][0] is not None:
        crosshair(canvas, 24, 60, row["pixel"][0], row["pixel"][1])

    x = 24 + VIEW + 20
    y = 300
    put(canvas, f"decision {row['i'] + 1} / {len(rows)}" + ("   [moving]" if moving else ""),
        x, y, 0.62, FG, 2)
    y += 34

    if row.get("parse_error"):
        y = block(canvas, f"unparseable reply: {row['parse_error']}", x, y, 60, 0.46, BAD)
    else:
        px = row.get("pixel") or [None, None]
        pixel = f"({px[0]:.0f}, {px[1]:.0f})" if px[0] is not None else "-"
        put(canvas, f"action   {row.get('action')}", x, y, 0.5, ACCENT); y += 22
        put(canvas, f"pixel    {pixel}   height {row.get('height_m')} m", x, y, 0.5); y += 22
        put(canvas, f"gripper  {row.get('gripper')}", x, y, 0.5); y += 28

        put(canvas, "model says it sees", x, y, 0.44, DIM); y += 20
        y = block(canvas, row.get("see") or "-", x, y, 52, 0.45)
        y += 8
        recall = row.get("recall")
        put(canvas, "recall", x, y, 0.44, DIM); y += 20
        y = block(canvas, recall or "(empty - no memory was given)", x, y, 52, 0.45,
                  FG if recall else DIM)
        y += 10
        put(canvas, f"result   {row.get('note', '-')}", x, y, 0.45, DIM); y += 22
        sw = row.get("swing_count", -1)
        colour = OK if row.get("success") else (BAD if row.get("fail") else DIM)
        put(canvas, f"passes   {sw}", x, y, 0.45, colour); y += 22

    # the reply as it arrived, which is the decision itself rather than a summary
    put(canvas, "raw reply", x, 560, 0.44, DIM)
    block(canvas, (row.get("raw") or "").replace("\n", " ")[:300], x, 580, 62, 0.4, DIM, 16)

    hy = 60 + VIEW + 46
    n = history_panel(canvas, 24, hy, 170, rows, i)
    put(canvas, f"{n} commands so far", 210, hy + 20, 0.46, DIM)
    put(canvas, "every target the model has named, in order", 210, hy + 42, 0.42, DIM)
    timeline(canvas, 210, hy + 66, 240, rows, i)
    return canvas


class H264Writer:
    """Pipe BGR frames into ffmpeg. imageio-ffmpeg ships the binary.

    yuv420p and an even frame size are what browsers require; +faststart puts
    the index first so the file plays before it is fully read.
    """

    def __init__(self, path: Path, fps: int, size: tuple[int, int], crf: int = 23):
        import subprocess

        import imageio_ffmpeg

        w, h = size
        assert w % 2 == 0 and h % 2 == 0, "H.264 needs even dimensions"
        self.proc = subprocess.Popen(
            [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error",
             "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}",
             "-r", str(fps), "-i", "-",
             "-c:v", "libx264", "-preset", "medium", "-crf", str(crf),
             "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)],
            stdin=subprocess.PIPE)
        self.frames = 0

    def write(self, frame) -> None:
        self.proc.stdin.write(frame.tobytes())
        self.frames += 1

    def release(self) -> None:
        self.proc.stdin.close()
        returncode = self.proc.wait()
        if returncode:
            raise RuntimeError(f"ffmpeg exited with status {returncode}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--out", default="")
    ap.add_argument("--fps", type=int, default=12)
    ap.add_argument("--hold", type=int, default=18, help="frames to hold each decision")
    ap.add_argument("--crf", type=int, default=23)
    args = ap.parse_args()

    run = Path(args.run)
    trace_path = run / "trace.jsonl"
    rows = [json.loads(line) for line in trace_path.read_text(encoding="utf-8").splitlines()
            if line.strip()]
    if not rows:
        raise SystemExit(f"no decisions found in {trace_path}")
    out = Path(args.out or run / "episode.mp4")
    writer = H264Writer(out, args.fps, (W, H), args.crf)

    for i, row in enumerate(rows):
        for _ in range(args.hold):
            writer.write(compose(run, rows, i))
        for png in sorted((run / f"step_{row['i']:03d}" / "motion").glob("*.png")):
            writer.write(compose(run, rows, i, motion_img=cv.imread(str(png)), moving=True))

    writer.release()
    duration = writer.frames / args.fps
    termination = "unknown"
    summary_path = run / "summary.json"
    if summary_path.exists():
        termination = json.loads(summary_path.read_text(encoding="utf-8")).get(
            "termination", "unknown")
    print(f"{len(rows)} decisions, {writer.frames} frames, {duration:.1f}s -> {out}  "
          f"({out.stat().st_size / 1e6:.1f} MB, H.264; termination={termination})")
    if len(rows) == 1:
        print("warning: the trace contains only one model decision; the video cannot show "
              "an episode that was never recorded")


if __name__ == "__main__":
    main()
