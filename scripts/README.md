# Command index

Run commands from the repository root. Begin with
[REPRODUCING.md](../docs/REPRODUCING.md) for the evaluated protocol and environment
setup. CLI help and `--dry-run` plans are separate from live API/simulator checks.

## Formal reproduction

| Command | Purpose |
| --- | --- |
| `run_robomme_sweep.py` | Paired RoboMME sweep; named provider, frozen manifest, no automatic episode retries |
| `run_multichoice_episode.py` | Original multi-turn episode interface; choose `--executor verified-skills` explicitly |
| `run_rmbench_sweep.py` | RMBench tasks × seed indices × repetitions, with managed policy server |
| `run_rmbench_eval.py` | Single-task evaluator used by the RMBench sweep; its default config is a historical Franka pilot |

RoboMME and RMBench memory labels have different meanings; see
[the architecture guide](../docs/ARCHITECTURE.md). Use fresh run roots after a code
change. RoboMME's portable sweep rejects changes to its tracked source fingerprints.
RMBench checks its frozen configuration keys, but does not reject every source
change automatically: use a fresh root manually when its code changes. Do not
edit old hashes to force an experiment to resume.

## Setup and supporting utilities

| Command | Purpose / side effects |
| --- | --- |
| `install_rmbench_integration.py` | Install/remove the managed XPolicyLab shim |
| `check_rmbench_env.py` | Inspect an existing RMBench checkout |
| `run_gpu.sbatch` | Select a configured RoboMME environment, then run a supplied script locally or on SLURM |
| `check_env.py` | Live simulator reset/render check; requires the GPU environment |
| `check_api.py` | Live authenticated API probe; not an offline test |
| `check_network.py` | Network connectivity probe |
| `make_episode_video.py` | Video utility also used by the native episode runner |
| `build_task_pack.py` | Historical annotated-dataset extraction; requires `--data-root` or `ROBOMME_PREPROCESSED_ROOT` |
| `_robomme_tasks.py` | Shared immutable task/condition labels, not an executable entrypoint |

## Developer execution checks

`replay_multichoice_skills.py` and `audit_multichoice_skills.py` check numerical
motion and physical traces. Replay uses supplied action selections and is not a
fresh model evaluation. Read each tool's `--help` before running it. Replaying a
test scene requires `--diagnostic-replay`; the original test-split guards remain.

`run_rmbench_offline_probe.py` is a model-free Franka simulator diagnostic. Its
name means no model API, not no simulator; it is separate from offline pytest
and from the formal RMBench model evaluation.

`run_code_controller_episode.py`, `run_code_controller_sweep.py`,
`run_skill_acceptance.py` and `audit_skill_acceptance.py` belong to generated-code
controller development. They use a different decision protocol from the reported
multi-turn verified-skills evaluation. Their source hashes and tests remain.
The historical development evidence is in [the archive](../docs/archive/README.md).

## Relocated historical tools

These files moved from `scripts/NAME.py` to the paths below. There are no duplicate
compatibility launchers at the old paths; current formal commands above did not
move. The old tools retain their experimental behavior, defaults and retry rules.

| New directory | Files |
| --- | --- |
| `legacy/` | `lift.py`, `probe_decision.py`, `swingx_session.py`, `run_model_episode.py`, `run_swingx_policy.py` |
| `legacy/` | `run_control_history_ablation.py`, `run_full_control_history_ablation.py`, `summarize_control_history_ablation.py` |
| `diagnostics/` | `probe_control.py`, `scene_probe.py`, `smoke_servo.py`, `check_seed_variation.py` |

For example, the old `python scripts/lift.py ...` command is now
`python scripts/legacy/lift.py ...`. A simulator probe is now invoked as
`bash scripts/run_gpu.sbatch scripts/diagnostics/scene_probe.py`.
The historical ablation summarizer expects its original `episode_NNN/TASK/MODE`
layout; do not use it to summarize the new portable sweep's output.
