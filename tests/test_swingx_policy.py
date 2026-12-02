"""The policy's pass count must come from memory, and a memory that cannot
count must make it misbehave.

Run:  .venv/bin/python tests/test_swingx_policy.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from robomem.memory.event_log import EventLog, SummarisingLog  # noqa: E402
from robomem.policy.swingx_perception import Scene  # noqa: E402
from robomem.policy.swingx_policy import PASS_LEFT, PASS_RIGHT, SwingXPolicy  # noqa: E402

SCENE = Scene(cube=np.array([-0.042, -0.006, 0.02]),
              right_target=np.array([-0.110, -0.188, 0.005]),
              left_target=np.array([-0.080, 0.235, 0.005]),
              button=np.array([-0.207, 0.106, 0.0075]),
              pixels={})


def run(memory, n_repeats=3, limit=40):
    """Drive the phase machine, consolidating between commands.

    flush() is background sleep-time compute in the real loop, so it is called
    here too: a store that consolidates has to actually get the chance to.
    """
    policy = SwingXPolicy(scene=SCENE, memory=memory, n_repeats=n_repeats)
    labels = []
    for t in range(limit):
        cmd = policy.next_command()
        if cmd is None:
            break
        labels.append(cmd.label)
        policy.on_landed(cmd, t=t)
        memory.flush()
    return labels


def test_count_preserving_memory_gives_exactly_the_right_passes():
    labels = run(EventLog(), n_repeats=3)
    assert labels.count(f"swing {PASS_RIGHT}") == 3
    assert labels.count(f"swing {PASS_LEFT}") == 3
    assert labels[-1] == "press button"


def test_passes_alternate_starting_on_the_right():
    labels = [l for l in run(EventLog(), n_repeats=3) if l.startswith("swing")]
    assert labels == [f"swing {PASS_RIGHT}", f"swing {PASS_LEFT}"] * 3


def test_two_repeats_gives_four_passes():
    labels = run(EventLog(), n_repeats=2)
    assert sum(1 for l in labels if l.startswith("swing")) == 4


def test_summarising_memory_never_finishes_swinging():
    """Consolidation caps every count at one, so the policy keeps swinging and
    would overshoot max_swings and fail the episode."""
    labels = run(SummarisingLog(), n_repeats=3, limit=30)
    swings = [l for l in labels if l.startswith("swing")]
    assert len(swings) >= 20            # ran to the limit instead of stopping at 6
    assert "press button" not in labels


def test_the_count_lives_in_memory_not_the_policy():
    memory = EventLog()
    policy = SwingXPolicy(scene=SCENE, memory=memory, n_repeats=3)
    memory.record(PASS_RIGHT, t=0)
    memory.record(PASS_LEFT, t=1)
    assert policy.passes() == (1, 1)
    memory.reset()
    assert policy.passes() == (0, 0)


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print(f"  ok  {fn.__name__}")
    print(f"swingx_policy: {len(fns)} tests passed")
