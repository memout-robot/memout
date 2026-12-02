"""Ask a model for one command on a saved frame, and show what came back.

Cheap way to compare models and iterate on the prompt without a simulator:

    python scripts/legacy/probe_decision.py --model qwen3-vl-30b-a3b-instruct
    python scripts/legacy/probe_decision.py --model gpt-6-astra --memory summarising

The --memory switch is the experiment in miniature. Both variants are handed the
same three passes; one reports them individually and the other consolidates them
into one mention. A model that engages with its memory should answer differently.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from robomem.core.cache import DiskCache  # noqa: E402
from robomem.core.model import build_model, provider  # noqa: E402
from robomem.core.runtime import load_env_file  # noqa: E402
from robomem.memory.event_log import EventLog, SummarisingLog  # noqa: E402
from robomem.policy.model_policy import (  # noqa: E402
    ask, parse_model_action, render_messages,
)

TASK = ("pick up the green cube, move it to the top of the right-side target, then "
        "to the top of the left-side target, repeating this back and forth motion "
        "three times, finally press the button to stop")
PASSES = [("pass_right", 140), ("pass_left", 170), ("pass_right", 205)]


def main() -> None:
    load_env_file()
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen3-vl-30b-a3b-instruct")
    ap.add_argument("--provider", default="auto",
                    help="hosted endpoint: auto, openrouter, or abaka")
    ap.add_argument("--step", default="runs/sessions/s01/step_0000")
    ap.add_argument("--memory", choices=("event", "summarising"), default="event")
    ap.add_argument("--cache", default="")
    ap.add_argument("--max-tokens", type=int, default=800)
    args = ap.parse_args()

    import cv2 as cv

    step = Path(args.step)
    obs = json.loads((step / "obs.json").read_text())
    frames = {name: cv.cvtColor(cv.imread(str(step / f"{name}.png")), cv.COLOR_BGR2RGB)
              for name in ("base", "wrist") if (step / f"{name}.png").exists()}

    store = EventLog() if args.memory == "event" else SummarisingLog()
    for kind, t in PASSES:
        store.record(kind, t=t)
    store.flush()

    messages = render_messages(TASK, frames, obs["tcp_pos_m"],
                               gripper_open=obs["gripper_qpos"][0] > 0.03,
                               memory_text=store.read().text)
    print(f"memory ({args.memory}) shown to the model:")
    for line in store.read().text.splitlines():
        print(f"  {line}")

    model = build_model("api", model=args.model, max_tokens=args.max_tokens,
                        **provider(args.provider))
    cache = DiskCache(args.cache) if args.cache else None

    t0 = time.time()
    resp = ask(model, messages, cache=cache)
    print(f"\n{args.model}  {time.time() - t0:.1f}s  "
          f"tokens in/out={resp.tokens_in}/{resp.tokens_out}")
    print(f"raw: {resp.text[:600]}")
    try:
        a = parse_model_action(resp.text, args.model)
    except Exception as e:                        # noqa: BLE001 - report, do not crash
        print(f"PARSE FAILED: {type(e).__name__}: {e}")
        return
    print(f"parsed: action={a.action} pixel=({a.col},{a.row}) "
          f"height={a.height_m} gripper={a.gripper} record={a.record}")
    print(f"  see   : {a.see}")
    print(f"  recall: {a.recall or '(empty -- the model ignored its memory)'}")


if __name__ == "__main__":
    main()
