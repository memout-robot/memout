"""Task-language clarifications for RMBench.

Notes may explain task semantics, but must not encode poses, trajectories, or a
benchmark-private solution.  Grounding and execution remain separate layers.
"""

from __future__ import annotations


_NOTES = {
    "observe_and_pickup": (
        "The target is defined by its identity during the initial observation phase. "
        "Remember its category and instance-level appearance across the wall occlusion, "
        "then act on that same-looking object when the pickup phase makes the objects "
        "available again. Different instances can share a category, so use a visually "
        "specific memory description, but keep target.query to a short concrete noun "
        "phrase suitable for an object detector (for example, 'white pen'); use a "
        "semantic spatial_hint such as center-left when the current scene contains "
        "multiple candidates. The grasp skill owns the complete "
        "pre-grasp, identity confirmation, wrist refinement, approach, close, and lift "
        "sequence; a separate reach before grasp is unnecessary."
    ),
    "place_block_mat": (
        "Each block must visit the green mat and later return to the same blue mat "
        "where that block originally began. Process the blocks in spatial "
        "left-to-right order, completing one block's visit and return before starting "
        "the next, so the single green mat remains unambiguous. Before a block leaves its blue mat, "
        "remember the block's identity and original mat association in memory; do "
        "not infer the return location from its position after it has moved. Treat a "
        "destination reference as the concrete detector phrase 'green rectangular "
        "mat' with the semantic spatial hint 'bottommost in the head view' when the "
        "current scene contains several mat-like proposals. A named mat always uses "
        "target_role surface; never reinterpret it as an unconstrained region, because "
        "that can select arbitrary table area. If the named surface is too occluded, "
        "change the view and retry that surface grounding. For a block target, keep "
        "target.query to the detector noun phrase 'red block'; express a relation such "
        "as being on the green mat only in spatial_hint, rather than joining the block "
        "and mat into one detector query. Treat a "
        "block spatial_hint as a relation in the current head view only; do not name "
        "a wrist view there, because wrist imagery is used later for local refinement "
        "after the global target is locked. When reacquiring a block from the green "
        "mat for its return, choose a concrete arm that can reach both the block's "
        "current support and its remembered original mat; do not use auto for that "
        "return grasp, because nearest-arm selection does not know the later destination. "
        "Treat a "
        "visit or return as achieved only when the current visual evidence shows the "
        "block supported by the intended mat. The task is complete only after all "
        "three blocks have visibly visited the green mat and each is back on its own "
        "remembered original mat; choose done only then."
    ),
    "cover_blocks": (
        "Cover the blocks in spatial left-to-right order and remember which block "
        "color is under each cover. A block counts as covered only when current visual "
        "evidence shows the cover placed over it; an attempted placement is not enough. "
        "For a movable cover, use the concrete detector noun phrase 'tan lid' and put "
        "left/middle/right relations in spatial_hint; a bare query such as 'lid' can "
        "confuse the small colored block with its nearby cover. The top handle is the "
        "semantic grasp part, while the global target remains the whole tan lid. "
        "After earlier placements, an unused lid can be occluded in the head view. "
        "If it is clearly visible in exactly one wrist image, identify the exact left "
        "or right wrist view in spatial_hint and use the matching arm; otherwise keep "
        "global grounding in the head view. "
        "When centering a held lid over a named block, use target_role part for that "
        "named block, not region: the lid is allowed to enclose a target smaller than "
        "its own footprint. Reserve target_role region for an actually free tabletop "
        "parking area when removing a lid. Choose that parking area on central free "
        "tabletop near and behind the corresponding block; avoid far-left or far-right "
        "table edges and corners even when they look visually clear. "
        "After all blocks are visibly covered, uncover them according to the remembered "
        "color order red, green, then blue. The task is complete only when all three "
        "blocks have been visibly uncovered in that order; choose done only then."
    ),
}


# Notes for the point interface say only what the benchmark instruction leaves
# implicit about the task's meaning.  They never mention detector phrases, arm
# choice, wrist views, or what to do after a failure: under the single-attempt
# protocol those are the harness's concerns, and a failure ends the episode.
_POINT_NOTES = {
    "observe_and_pickup": (
        "The target is defined by its appearance during the initial observation "
        "phase, before the screen hides it. While it is visible, record a visually "
        "specific description of it; the pickup phase shows several similar objects "
        "and you must point at the one that matches what you remember."
    ),
    "place_block_mat": (
        "Each block must visit the green mat and later return to the same blue mat "
        "where it originally began. Handle the blocks in left-to-right order, "
        "completing one block's visit and return before starting the next. Before a "
        "block leaves its blue mat, record which mat it came from; the image after it "
        "has moved no longer shows that. The task is complete only after all three "
        "blocks have visited the green mat and each is back on its own original mat."
    ),
    "battery_try": (
        "The slot holds two batteries side by side: the battery that starts on the "
        "left belongs in the slot's left half, the one on the right in its right "
        "half. Each battery can lie in it either way round. The dashboard needle swings over the moment the two "
        "batteries' directions form the right combination, wherever the batteries "
        "are at that moment, including a battery held in the gripper, and once "
        "swung it stays over even if a battery is moved again. So check the needle "
        "after every single move and credit a swing to the move just made. The task "
        "is complete only when both batteries lie in the slot in that right "
        "combination. Record which combinations you have already tried."
    ),
    "cover_blocks": (
        "Cover the blocks in left-to-right order, each with the lid behind it, and "
        "record which block color is under each lid. Then uncover them in the order "
        "red, green, blue: lift each lid and put it back where it originally stood. "
        "The task is complete only when all three blocks have been uncovered in that "
        "order."
    ),
    "put_back_block": (
        "Record which mat the block starts on before moving it to the center; after "
        "pressing the button, return it to that same mat."
    ),
    "rearrange_blocks": (
        "Record which block started between the mats and which started on a mat "
        "before anything moves; the second move uses the block that started on a mat."
    ),
    "swap_blocks": (
        "Record which tray each block started in. Only one block may be held at a "
        "time and a tray holds at most one block, so use the empty tray as the "
        "intermediate stop. Press the button only after both blocks are swapped."
    ),
    "press_button": (
        "Read the two numbers from the table first and record them. Each press "
        "request pushes a button exactly once, so request the left button as many "
        "times as the left number and the middle button as many times as the right "
        "number; count your presses in memory. Press the right button once at the end."
    ),
    "blocks_ranking_try": (
        "The goal is an arrangement the benchmark accepts; pressing the button checks "
        "the current arrangement. Record which arrangements have already been tried "
        "and rejected so you do not repeat them."
    ),
}


def note_for_task(task_name: str, target_spec: str = "query") -> str | None:
    """Return a semantic clarification, if this task needs one."""

    name = str(task_name).strip()
    if str(target_spec).strip().lower() == "point":
        return _POINT_NOTES.get(name)
    return _NOTES.get(name)
