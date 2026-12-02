"""Extract one RoboMME episode into a directory a model can be shown.

    python scripts/build_task_pack.py --episode 1000 --out runs/packs/swingx_ep1000

The preprocessed dataset interleaves all 16 tasks, 100 episodes each, in
epis_idx order, so SwingXtimes is episodes 1000-1099. Episode boundaries come
from binary search: epis_idx is non-decreasing in file index and a linear scan
would read about 190 GB, since every pickle holds two 256x256 images.

What the pack is for, in the pipeline's terms: this is step 2, the task. It
carries the final goal, the subgoal segmentation, and the grounded pixel targets
the annotation already provides. Step 1, the embodiment, cannot come from here:
the dataset's actions are joint-space and the model will be commanding
end-effector poses, so that pack has to be probed in simulation instead.

Note what SwingXtimes looks like in these labels: the right-side target keeps
the same pixel coordinates on every pass, and so does the left. Nothing visual
separates the first pass from the second. Only a count does.
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
from pathlib import Path

DATA: Path | None = None
N_FILES = 476857
EPISODES_PER_TASK = 100


def read(idx: int) -> dict:
    if DATA is None:  # guarded by main(); keeps imports and --help machine-independent
        raise RuntimeError("RoboMME preprocessed data root is not configured")
    with (DATA / f"{idx}.pkl").open("rb") as f:
        return pickle.load(f)


def episode_of(idx: int) -> int:
    return int(read(idx)["epis_idx"][0])


def first_file_of(episode: int, lo: int = 0, hi: int = N_FILES) -> int:
    while lo < hi:
        mid = (lo + hi) // 2
        if episode_of(mid) < episode:
            lo = mid + 1
        else:
            hi = mid
    return lo


def collect(episode: int) -> tuple[list[int], list[dict]]:
    start = first_file_of(episode)
    end = first_file_of(episode + 1, start, N_FILES)
    segments: list[dict] = []
    prev = None
    for i in range(start, end):
        d = read(i)
        sg = d["simple_subgoal"]
        step = int(d["step_idx"][0])
        if sg != prev:
            if segments:
                segments[-1]["end_step"] = step - 1
            segments.append({
                "index": len(segments),
                "subgoal": sg,
                "grounded": d["grounded_subgoal"],
                "start_step": step,
                "end_step": step,
                "start_file": i,
            })
            prev = sg
        else:
            segments[-1]["end_step"] = step
            segments[-1]["end_file"] = i
    return [start, end], segments


def main() -> None:
    global DATA

    ap = argparse.ArgumentParser()
    ap.add_argument("--episode", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument(
        "--data-root",
        default=os.environ.get("ROBOMME_PREPROCESSED_ROOT", ""),
        help="directory containing numbered .pkl files; defaults to "
             "$ROBOMME_PREPROCESSED_ROOT",
    )
    ap.add_argument("--frames-per-segment", type=int, default=2)
    args = ap.parse_args()

    DATA = Path(args.data_root).expanduser() if args.data_root else None
    if DATA is None or not DATA.is_dir():
        ap.error("set --data-root or $ROBOMME_PREPROCESSED_ROOT to the directory "
                 "containing 0.pkl ... 476856.pkl")

    out = Path(args.out)
    (out / "frames").mkdir(parents=True, exist_ok=True)

    (start, end), segments = collect(args.episode)
    head = read(start)

    import cv2 as cv

    saved = []
    for seg in segments:
        span = seg["end_step"] - seg["start_step"]
        for k in range(args.frames_per_segment):
            frac = (k + 1) / (args.frames_per_segment + 1)
            file_idx = seg["start_file"] + int(span * frac)
            d = read(min(file_idx, end - 1))
            step = int(d["step_idx"][0])
            for cam in ("image", "wrist_image"):
                name = f"seg{seg['index']}_step{step:04d}_{cam}.png"
                cv.imwrite(str(out / "frames" / name),
                           cv.cvtColor(d[cam], cv.COLOR_RGB2BGR))
            saved.append({
                "segment": seg["index"], "step": step,
                "subgoal": d["simple_subgoal"], "grounded": d["grounded_subgoal"],
                "joint_state": [round(float(v), 5) for v in d["state"]],
            })

    manifest = {
        "episode": args.episode,
        "task_index": args.episode // EPISODES_PER_TASK,
        "prompt": head["prompt"],
        "files": {"start": start, "end": end, "n_steps": end - start},
        "segments": segments,
        "frames": saved,
        "note": (
            "state and actions in this dataset are joint-space: seven absolute "
            "Panda joint angles plus gripper. The model commands end-effector "
            "poses, so use this pack for the task, not for the embodiment."
        ),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))

    print(f"episode {args.episode}: files {start}..{end} ({end - start} steps)")
    print(f"prompt: {head['prompt']}")
    for s in segments:
        print(f"  seg{s['index']}  {s['start_step']:>4}-{s['end_step']:<4}  {s['grounded']}")
    print(f"wrote {len(saved)} frame pairs to {out}")


if __name__ == "__main__":
    main()
