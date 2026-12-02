# Evaluated architecture

This guide describes the frozen evaluation paths integrated into main. The
[archive](archive/README.md) contains the initial generic design, early SwingX
pilots and generated-code experiments; those are different stages of the project.

## RoboMME

`scripts/run_robomme_sweep.py` plans tasks, episodes and paired visual-history
conditions, freezes source/notes/settings and launches the unchanged
`scripts/run_multichoice_episode.py` in the installed benchmark environment.
The episode runner constructs each model request, validates JSON selections,
executes actions, and saves native summaries, observations, traces and video.

| Stage | Implementation / boundary |
| --- | --- |
| Observation and goals | Official RoboMME environment and demonstrations |
| Model input | Current RGB, official goal, interface text, frozen task notes, textual action history, available demo sheet and optional past-control sheet |
| Decision | Independent API request; JSON action choice and optional `[row, col]` point |
| Grounding | Retained official option metadata and simulator geometry |
| Execution | `adapters/robomme_skill_actions.py`, `adapters/robomme_skill_executor.py`, numerical skills/IK in `code_controller/` |
| Artifacts | Native outcome plus action, image and skill traces; developer audits are separate commands |

`verified-skills` replaces official semantic solve closures for control, while
the optional `oracle` executor preserves the original behavior. Geometry,
numerical IK, official reset/demo generation and evaluation remain. This does not
establish fully oracle-free perception or control. The evaluated model chooses
structured actions; it is not writing arbitrary Python during this evaluation.

`contact-sheet` adds up to a 24-frame chronological sheet uniformly sampled from
past control motion. `none` removes only that sheet. Both retain demonstration
images when available, current RGB, notes and textual action history. Neither
condition relies on a persistent hidden API conversation.

## RMBench

`scripts/run_rmbench_sweep.py` manages the XPolicyLab policy server and invokes
`scripts/run_rmbench_eval.py`. The installed shim in
`integrations/xpolicylab/AgenticRoboMem/` imports this source checkout. It delegates
to `integrations/rmbench_bootstrap.py` and `integrations/rmbench_runtime.py`.

| Stage | Implementation / boundary |
| --- | --- |
| Decision and memory text | `policy/skill_policy.py`, frozen `policy/rmbench_prompt_notes.py` and explicit event history |
| Target perception | Point-prompted SAM2 and RGB-D geometry in `perception/` |
| Execution | `skills/manipulation.py`, embodiment adapters, persistent target tracking and low-level planning |
| Benchmark interface | XPolicyLab shim and public observation/action conversion |
| Evaluation | Official evaluator, including its enabled expert feasibility check |

The reported full sweep uses ALOHA-agilex with `all_tasks_point_aloha.yaml`,
disabled grasp refinement and harness arm selection. Initial Franka pilots and
text-query/refinement experiments are retained but are not that result condition.
Task instructions/notes can be benchmark-specific; the motion and memory
interfaces are separate layers.

| Mode | Explicit history in model input |
| --- | --- |
| `symbolic_visual_memory` | Text events plus historical images |
| `symbolic_memory` | Text events only |
| `no_memory` | Neither historical text events nor historical images |

Current observation and task/interface information remain in every mode. Robot
execution still maintains target/controller state. These modes are therefore not
interchangeable with RoboMME's control-image-only ablation.

## Source map and scope

Paths in this table are relative to `src/robomem/`.

| Directory | Responsibility |
| --- | --- |
| `core/` | Model/provider interfaces, cache, budgets, trace and environment utilities |
| `perception/` | Contact sheets, RGB-D grounding, segmentation and target tracking |
| `adapters/`, `integrations/` | Benchmark-specific grounding, execution and wire protocols |
| `skills/`, `code_controller/` | Robot skills, numerical motion and generated-code development support |
| `policy/`, `memory/` | Decision prompts, explicit event history and experimental memory implementations |
| `envs/` | Observation/control helpers and additional benchmark interface scaffolds |

The RoboMemArena and generic `RoboMMEEnv` classes are incomplete interface
scaffolds. The evaluated RoboMME runner imports the upstream benchmark directly;
the presence of those classes is not evidence of an additional working adapter.
The `MemoryStore` abstraction in the initial design is not the sole mechanism
constructing historical inputs in the evaluated runners.

## Machine configuration

Install upstream simulators and assets separately. Configure `ROBOMME_ENV` for
the optional environment/SLURM launcher and `ROBOMME_PREPROCESSED_ROOT` for the
annotated-data extraction utility. The latter no longer assumes a personal
cluster directory. Configure `RMBENCH_ROOT` and use an explicit checkout/run root
as described in [REPRODUCING.md](REPRODUCING.md).

No cleanup changes the evaluated task prompts, memory selection, physical skill
parameters or result values. RoboMME's portable sweep hashes tracked Python
sources and notes, including its task table and video helper; it does not hash all
repository metadata. RMBench retains its original configuration-compatibility
checks and records source versions, but does not automatically reject all code
changes on resume. Use a fresh experiment root after source changes and retain
old manifests.
