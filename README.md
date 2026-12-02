# agentic-robo-mem

A training-free robot memory evaluation harness for RoboMME and RMBench. A vision
model selects actions through a structured interface; benchmark adapters execute
robot skills and save observations, model responses, actions, videos and outcomes.

This checkout combines the frozen implementations used in the October 2026
held-out evaluation. Release cleanup does not retune the prompts, memory, or skills.

- [Reproduction and environment setup](docs/REPRODUCING.md)
- [Architecture and input boundaries](docs/ARCHITECTURE.md)
- [Results, provenance and limitations](docs/RESULTS.md)
- [Machine-readable result aggregates](docs/results/heldout_20261022.json)
- [Command index](scripts/README.md) and [configuration index](configs/README.md)
- [Credential configuration](docs/SECRETS.md)

## Evaluated interfaces

| Benchmark | Execution | Memory conditions |
| --- | --- | --- |
| RoboMME | Multi-turn JSON action/point selections with numerical `verified-skills`; the original Oracle executor remains available | `contact-sheet` or `none`, changing past control images only |
| RMBench | Point-targeted skills, SAM2 segmentation and geometric grounding; ALOHA-agilex in the reported full sweep | `symbolic_visual_memory`, `symbolic_memory`, `no_memory` |

RoboMME `none` still receives the demonstration, current image, textual action
history and task notes. It is **not** the same ablation as RMBench `no_memory`.
RoboMME retains simulator geometry and official option metadata for grounding;
the numerical executor replaces official semantic solve closures, not every
privileged component. RMBench retains its official expert feasibility check.
The skills were developed iteratively with coding-agent assistance; this is not
a faithful reproduction of the RAX system.

## Lightweight setup

From a source checkout, Python 3.11+ and `uv` are sufficient for offline tests and
planning. This does not install the simulators, SAM2 weights or GPU dependencies.

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -e '.[dev]'
.venv/bin/python -m pytest -q
```

Inspect the complete paired RoboMME held-out plan without an API call or simulator:

```bash
.venv/bin/python scripts/run_robomme_sweep.py \
  --out-root runs/heldout_gpt6 \
  --episode-start 10 --num-episodes 10 --control-history both \
  --model openai/gpt-6-astra --provider openrouter --formal --dry-run
```

This prints 320 commands: 16 tasks × 10 episodes × two conditions. Real execution
requires the separate benchmark environment; see [the reproduction guide](docs/REPRODUCING.md).
Credentials belong in environment variables or `~/.config/robomem/env`, never in
tracked configs. For real RoboMME runs, export the file into the shell as shown
in the reproduction guide. A paid run starts only after removing `--dry-run`.

## Held-out results

Episodes/seed indices 10–19 use frozen notes, prompts and skills. Episodes 0–9 were
used during development and are reported separately in the results document.

| Benchmark | Model | Condition | Success |
| --- | --- | --- | ---: |
| RoboMME | GPT-6 Astra | Contact sheet | 147/160 (91.88%) |
| RoboMME | GPT-6 Astra | No past control images | 122/160 (76.25%) |
| RoboMME | Opus 5.5 | Contact sheet | 134/160 (83.75%) |
| RoboMME | Opus 5.5 | No past control images | 111/160 (69.38%) |
| RMBench | GPT-6 Astra | Symbolic + visual | 97/100 |
| RMBench | GPT-6 Astra | Symbolic | 95/100 |
| RMBench | GPT-6 Astra | No memory | 0/100 |

Three RMBench indices resolved to different actual simulator seeds across
conditions. On the common 97-scene subset the results are 94/97, 93/97 and 0/97;
the full 100-scene rates must not be described as strictly paired.
These are new instances of known task families, not held-out task families.
The release has offline validation; it does not claim a fresh simulator rerun.

## Repository map

| Path | Purpose |
| --- | --- |
| `src/robomem/` | Models, memory, skills, grounding and benchmark integrations |
| `scripts/run_multichoice_episode.py` | RoboMME episode runner, both executor choices |
| `scripts/run_robomme_sweep.py` | Portable paired RoboMME sweep and dry-run plans |
| `scripts/run_rmbench_sweep.py` | RMBench task/seed/repetition sweeps |
| `integrations/xpolicylab/` | Managed RMBench/XPolicyLab policy shim |
| `configs/robomme/`, `configs/rmbench/` | Frozen task notes and benchmark configs |
| `tests/` | Offline behavioral and integration tests |
| `scripts/legacy/`, `scripts/diagnostics/` | Relocated early pilots and simulator probes |
| `docs/` | Current reproduction, architecture and results documentation |
| `docs/archive/` | Earlier experiments, debugging evidence and completed plans |
| `runs/` | Ignored local experiment artifacts |

See [CONTRIBUTING.md](CONTRIBUTING.md) for offline checks and experiment-preservation
rules. Historical pilots and generated-code controller experiments remain available
for provenance; the [command index](scripts/README.md) lists moved tool paths.
They are not interchangeable with the evaluated multi-turn interface.
Upstream benchmarks, datasets, model weights and raw experiment dumps are not
bundled. A distribution license and paper citation have not yet been selected;
consult the respective upstream licenses for third-party dependencies.
