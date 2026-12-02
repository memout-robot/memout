"""Memory representation is shared and isolated across benchmarks."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from robomem.core.skill import (  # noqa: E402
    ArmName,
    CanonicalEvent,
    SkillName,
    SkillRequest,
    SkillResult,
    SkillStatus,
)
from robomem.memory.episode_history import EpisodeHistory, MemoryMode  # noqa: E402
from robomem.perception.contact_sheet import render_contact_sheet  # noqa: E402


def event(decision: int, skill: str = "press") -> CanonicalEvent:
    request = SkillRequest.from_dict({"skill": skill, "target": "left button"})
    result = SkillResult(
        status=SkillStatus.SUCCEEDED,
        skill=SkillName(skill),
        arm=ArmName.LEFT,
        observed_effects={"contact": True},
    )
    return CanonicalEvent.from_result(decision, request, result)


def indexed_frames(count: int = 25) -> list[np.ndarray]:
    return [np.full((32, 40, 3), index, dtype=np.uint8) for index in range(count)]


def test_contact_sheet_uses_24_uniform_time_ordered_tiles():
    frames = indexed_frames()
    sheet = render_contact_sheet(frames)
    assert sheet.shape == (4 * 32, 6 * 40, 3)
    expected_indices = np.linspace(0, len(frames) - 1, 24).astype(int).tolist()
    observed = []
    for tile_index in range(24):
        row, col = divmod(tile_index, 6)
        observed.append(int(sheet[row * 32 + 31, col * 40 + 39, 0]))
    assert observed == expected_indices


def test_contact_sheet_preserves_rgb_and_draws_readable_frame_labels():
    frames = [np.full((32, 40, 3), [10, 20, 30], dtype=np.uint8)]
    sheet = render_contact_sheet(frames)
    assert sheet[31, 39].tolist() == [10, 20, 30]
    assert np.any(sheet[:24, :24] != np.array([10, 20, 30], dtype=np.uint8))


def test_three_memory_modes_change_only_explicit_memory_payload():
    frame = np.full((32, 40, 3), 17, dtype=np.uint8)
    histories = {
        mode: EpisodeHistory(mode=mode)
        for mode in (
            MemoryMode.NO_MEMORY,
            MemoryMode.SYMBOLIC_MEMORY,
            MemoryMode.SYMBOLIC_VISUAL_MEMORY,
        )
    }
    for history in histories.values():
        history.record(event(1), frame)

    none = histories[MemoryMode.NO_MEMORY].read()
    symbolic = histories[MemoryMode.SYMBOLIC_MEMORY].read()
    visual = histories[MemoryMode.SYMBOLIC_VISUAL_MEMORY].read()

    assert none.text is None and none.images is None
    assert symbolic.text is not None and symbolic.images is None
    assert visual.text == symbolic.text
    assert visual.images is not None and len(visual.images) == 1
    assert visual.images[0].shape == (128, 240, 3)
    assert none.meta["mode"] == "no_memory"
    assert symbolic.meta["event_count"] == visual.meta["event_count"] == 1


def test_repeated_events_remain_repeated_in_symbolic_memory():
    history = EpisodeHistory(mode="symbolic_memory")
    frame = np.zeros((32, 40, 3), dtype=np.uint8)
    history.record(event(4), frame)
    history.record(event(5), frame)
    payload = history.read()
    assert payload.text.count('"skill":"press"') == 2
    assert payload.text.splitlines()[0] != payload.text.splitlines()[1]


def test_record_copies_frames_and_reset_clears_everything():
    history = EpisodeHistory(mode="symbolic_visual_memory")
    frame = np.full((32, 40, 3), 8, dtype=np.uint8)
    history.record(event(1), frame)
    frame[:] = 99
    assert history.read().images[0][31, 39, 0] == 8
    history.reset()
    payload = history.read()
    assert payload.meta["event_count"] == 0
    assert payload.text is None and payload.images is None


if __name__ == "__main__":
    tests = [value for name, value in sorted(globals().items()) if name.startswith("test_")]
    for test in tests:
        test()
        print(f"  ok  {test.__name__}")
    print(f"memory_parity: {len(tests)} tests passed")
