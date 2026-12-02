"""The count-preserving property, stated as a test.

Run:  .venv/bin/python tests/test_event_log.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from robomem.core.types import Observation  # noqa: E402
from robomem.memory.event_log import EventLog, SummarisingLog  # noqa: E402

PASSES = [("pass_right", 0), ("pass_left", 1), ("pass_right", 2),
          ("pass_left", 3), ("pass_right", 4), ("pass_left", 5)]


def fill(store):
    for kind, t in PASSES:
        store.record(kind, t=t)
    return store


def test_event_log_keeps_every_occurrence():
    store = fill(EventLog())
    assert store.count("pass_right") == 3
    assert store.count("pass_left") == 3
    assert len(store.read().text.splitlines()) == 6


def test_summarising_log_loses_the_count():
    """The summary is still true and still readable. It just cannot be counted."""
    store = fill(SummarisingLog())
    assert store.count("pass_right") == 3          # before consolidation
    store.flush()
    assert store.count("pass_right") == 1          # after
    assert len(store.read().text.splitlines()) == 2


def test_write_accepts_events_through_the_observation_interface():
    store = EventLog()
    for kind, t in PASSES:
        store.write(Observation(t=t, episode_id="e", meta={"event": kind}))
    assert store.counts() == {"pass_right": 3, "pass_left": 3}


def test_reset_clears():
    store = fill(EventLog())
    store.reset()
    assert store.counts() == {}
    assert "nothing yet" in store.read().text


def test_snapshot_is_human_readable(tmp=Path("/tmp/robomem_event_log.json")):
    import json
    fill(EventLog()).snapshot(tmp)
    rows = json.loads(tmp.read_text())
    assert len(rows) == 6 and rows[0]["kind"] == "pass_right"


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print(f"  ok  {fn.__name__}")
    print(f"event_log: {len(fns)} tests passed")
