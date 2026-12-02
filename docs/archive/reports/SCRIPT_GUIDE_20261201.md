# Experiment scripts

## Supported reproduction entrypoints

Start with [the reproduction guide](../../REPRODUCING.md). The evaluated
multi-turn paths are:

| Script | Purpose |
| --- | --- |
| `run_robomme_sweep.py` | Portable paired RoboMME task/episode sweep; `--dry-run` needs no simulator or credentials |
| `run_multichoice_episode.py` | Original RoboMME episode interface; select `--executor verified-skills` explicitly |
| `run_rmbench_sweep.py` | RMBench task/seed/repetition sweep and dry-run planning |
| `install_rmbench_integration.py` | Install/remove the managed XPolicyLab policy shim |
| `check_rmbench_env.py` | Inspect an existing RMBench environment |

The sections below preserve historical pilots and developer diagnostics. Their
defaults, embodiments and evaluation protocols may differ from the held-out
release; do not treat every legacy script as a main-results entrypoint.

## Historical setup and diagnostics

Machine paths and credentials stay in `~/.config/robomem/env`; useful entries are
`RMBENCH_ROOT`, `ROBOMEM_RUN_ROOT`, `AGENTIC_ROBO_MEM_ROOT`, and the variable named by
`model.key_env` (the default is `OPEN_ROUTER_KEY`).

For the initial RMBench dual-Franka cycle:

```bash
python scripts/check_rmbench_env.py --json
python scripts/install_rmbench_integration.py --rmbench-root "$RMBENCH_ROOT"
python scripts/run_rmbench_eval.py --dry-run
```

Start the policy server in another shell using the same environment and repository config:

```bash
python "$RMBENCH_ROOT/XPolicyLab/client_server/ws/model_server.py" \
  --config-path configs/rmbench/agentic_policy.yaml
```

Then run one simulator seed. Runs are sequential by default to avoid Vulkan contention:

```bash
python scripts/run_rmbench_eval.py --seeds 0
```

The same command resumes automatically: completed seeds are skipped, interrupted attempts
are retained in `attempts.json`, and incompatible model/memory/embodiment changes are
rejected. To clean up only the managed XPolicyLab shim:

```bash
python scripts/install_rmbench_integration.py --rmbench-root "$RMBENCH_ROOT" --remove
```

The launcher installs a hash-named task config and never edits RMBench's `demo_clean.yml`.

## RoboMME: same multi-turn agent, different executor

`run_multichoice_episode.py` still defaults to the original Oracle executor.
The opt-in `--executor verified-skills` uses our numerical skills while retaining
the original JSON choices/pixels, goals, current RGB, textual action history and
optional chronological 24-frame control-history sheet. It does NOT ask the
evaluated model to generate Python. Memory modules and the contact-sheet renderer
are unchanged.

The original simulator-based candidate/target grounding is deliberately retained;
this is NOT an end-to-end oracle-free perception condition. Official option metadata
is reused, but the official semantic `solve` closures are never executed for control.
Official reset/demonstration generation and host-only evaluation remain in use.

The historical repaired task instructions are archived verbatim in
`configs/robomme/repaired_prompt_notes_20261012.json` (16 tasks, checked against558
historical decision rows). Use the SAME notes file for either executor when making
a paired comparison. With no file, the existing default notes remain unchanged.

After explicit formal-evaluation authorization ONLY:

```bash
python scripts/run_multichoice_episode.py --task VideoUnmask --episode 0 \
  --out runs/NEW_EXPERIMENT/VideoUnmask/test000 \
  --model openai/gpt-6-astra --provider openrouter \
  --control-history contact-sheet \
  --task-notes-file configs/robomme/repaired_prompt_notes_20261012.json \
  --executor verified-skills --formal
```

New-executor output directories must not already exist. The legacy default keeps
its previous behavior. `skill_actions.jsonl` records numerical-skill dispatch and
`actions.jsonl` records all physics commands. Normal episode videos and images
continue to be saved. Never combine these results with one-shot generated-Python
controller runs as a single policy condition.

For zero-API developer motion checks, replay a frozen JSON choice/point trace:

```bash
python scripts/replay_multichoice_skills.py --task MoveCube --episode 0 \
  --split val --commands-from PATH_TO_VAL_COMMANDS.jsonl \
  --out runs/NEW_CONTROL_CHECK
```

Replaying a test scene additionally requires `--diagnostic-replay`. These controls
are always labeled NONFORMAL and must never be counted as fresh model performance.
They do not call a model or load API credentials. Every run saves source/command
hashes, initial/final public observations, full motion video and physical traces.

StopCube needs special disclosure: the original Oracle wait reads the required
event time and truncates its waits accordingly. Our `wait` advances a fixed10
control steps (0.5 seconds at20Hz), with no required visit/time lookup. This changes
action duration and may require more decisions, but adds no timing hint, counter,
summary or memory representation. Physical timing controls explicitly supply a
developer-chosen command sequence; they are not GPT memory results.

The new executor preserves empty-wrist heading for vertical button contact and
rejects per-step IK branches farther than0.25rad joint-space norm BEFORE actuation.
This guard is not a global reachability or collision-free-path guarantee. A valid
requested action rejected by the numerical executor remains a planner issue to
diagnose, not an agent-memory error. Readiness requires both task outcomes AND
physical trace checks; a native success flag alone is insufficient.

Audit a completed developer-control cohort independently of native success:

```bash
python scripts/audit_multichoice_skills.py \
  --root runs/planner_adapter_development_20261018/v014_acceptance
```

The command exits nonzero for incomplete coverage, changed sources/commands,
missing artifacts, unsafe trajectories or failed controls. It does not call models
or change raw episode outcomes. Test-scene development is adaptive evidence, not
an untouched held-out evaluation.

## Repeated sweeps and the single-attempt ablation

`run_rmbench_sweep.py` runs task x seed x repetition with one policy server per
repetition and one evaluator process per seed. Three sweep configs exist, forming the
ablation in `docs/superpowers/specs/2026-10-09-rmbench-single-attempt-protocol-design.md`:

| Config | Arm | What it is |
| --- | --- | --- |
| `configs/rmbench/all_tasks.yaml` | A | text-query grounding, wrist refinement, model-driven retries |
| `configs/rmbench/all_tasks_no_refinement.yaml` | B | A with `grasp_refinement.mode: disabled` |
| `configs/rmbench/all_tasks_point.yaml` | C | point interface, single-attempt protocol, compact memory |

```bash
AGENTIC_ROBO_MEM_ROOT=$PWD PYTHONPATH=$PWD/src \
python scripts/run_rmbench_sweep.py \
  --config configs/rmbench/all_tasks_point.yaml \
  --tasks observe_and_pickup,place_block_mat --seeds 100000 --repetitions 1 \
  --rmbench-root "$RMBENCH_ROOT" --run-root runs/rmbench_point_pilot
```

Under arm C the sweep `summary.json` carries a `protocol` block with failure-class
counts and the planning-correct, end-to-end and execution-conditioned success rates.
Set `ROBOMEM_CACHE_ROOT` to a netscratch directory to share the model-call cache
across runs; otherwise it lives under the run root.
