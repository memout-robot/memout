# Configuration index

Configuration paths and contents are preserved for historical reproducibility.
Use this index to select the evaluated protocol rather than assuming a launcher's
default is the paper's full-sweep setting.

## Evaluated full sweep

| File | Role |
| --- | --- |
| `robomme/repaired_prompt_notes_20261012.json` | Frozen full task notes used in both RoboMME models/conditions |
| `rmbench/all_tasks_point_aloha.yaml` | ALOHA-agilex point-targeted, single-attempt baseline for the reported three-condition sweep |
| `rmbench/aloha_demo_clean.yaml` | ALOHA scene/task configuration referenced by that baseline |

Generate held-out RMBench variants from the ALOHA baseline as shown in
[REPRODUCING.md](../docs/REPRODUCING.md). Those variants change memory mode,
condition identity, indices, repetitions, source location and port; they do not
retune skills or task notes. The base file itself retains historical seed and
repetition defaults, so it is not a ready-made held-out experiment command.

The RoboMME notes hash and historical versions are in
[RESULTS.md](../docs/RESULTS.md). The portable sweep passes the file explicitly;
the native episode runner's built-in notes remain available for older commands.

## Development and alternative protocols

| File | Status / purpose |
| --- | --- |
| `robomme/interface_only_notes_20261021.json` | Removes task-specific notes for the development ablation; not used in the reported held-out sweep |
| `rmbench/agentic_policy.yaml` | Initial single-task dual-Franka pilot; default of `run_rmbench_eval.py` |
| `rmbench/all_tasks.yaml` | Earlier Franka, text-query grounding and refinement configuration; default of the original RMBench sweep |
| `rmbench/all_tasks_no_refinement.yaml` | Earlier Franka configuration with refinement disabled |
| `rmbench/all_tasks_point.yaml` | Earlier Franka point-interface/single-attempt configuration |
| `rmbench/franka_demo_clean.yaml` | Scene/task configuration for the Franka pilots |
| `base.yaml`, `closed_loop.yaml` | Initial generic harness templates, not the full-sweep reproduction settings |

Keep credentials outside YAML. `model.key_env` stores a variable name only; see
[SECRETS.md](../docs/SECRETS.md). Resolve local installation/cache/run locations
through environment variables or local generated configs. Do not commit private
absolute paths, weights or API keys.
