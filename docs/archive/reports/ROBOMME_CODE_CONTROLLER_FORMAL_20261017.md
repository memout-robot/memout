# Frozen formal run: RoboMME code controller, 2026-10-17

The user authorized formal experiments after the completed development checkpoint.
This run uses all 16 task families, official test episodes 0–9 (160 episodes).
It does not reuse successful development programs or provide previous failures.

## Frozen method

- GPT-6 Astra (`openai/gpt-6-astra`), OpenRouter, temperature 0, reasoning unspecified.
- One independent generation per episode, maximum 14,000 output tokens.
- Same prompt, 24-frame demonstration sheet, initial public observations and
  numerical APIs as checkpoint `515fdb7`.
- Frozen generated controller, no model call during execution; public RGB-D,
  calibration and measured robot state only. Generic IK remains available.
- 1,300 executed physics steps and 180 seconds controller runtime per episode.
- No feedback, syntax repair, execution repair, replay or best-of selection.
- Full original inputs/replies, controller code/hash, public observations,
  numerical traces, evaluator outcome, continuous video, timing and cost retained.
- Execution results do not cause changes to the prompt or controller infrastructure
  during this run. Source drift stops the sweep.

## Scheduling and accounting

One GPU environment at a time, supervised by a systemd user service. `manifest.json`
fixes the source hashes, protocol and command before the first paid request.
`progress.json` updates every 10 seconds and after every episode. Systemd's journal
and per-episode logs make hangs visible independently of the chat session.

Ordinary controller non-successes are retained and the next seed proceeds.
Infrastructure errors stop without automatic retries. Any subsequent intervention
must preserve the original evidence and explicitly document the protocol deviation.
The outer process watchdog is 900 seconds per episode, including reset and video.

Report first-attempt success by task and overall; report infrastructure errors
separately and include them in the attempted-episode ledger. Count all paid
generations, including unsuccessful controllers. Separate generation, execution
and total wall times. Final cost uses provider-reported usage, not a pricing estimate.

The 18 eventual development successes are not included in formal success counts.
The test split is held out from the new controller's train/val development, but
some official test seeds may have appeared in earlier semantic-oracle experiments.

## Verification before launch

Formal gate and sweep regressions were observed failing before implementation,
then passed. The full suite passed: 272 tests and 5 subtests. The simulator venv
does not contain pytest; an initial unittest discovery there failed to import six
pytest-based RMBench modules. The complete successful pytest run used a separate
uv test environment; no simulator dependencies were changed.
