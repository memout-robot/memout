# Reproducing the evaluated harness

Run commands from the repository root. The source checkout is required: the wheel
contains `robomem`, while scripts, benchmark shims and configs live in the checkout.
The release adds portable orchestration and documentation; evaluated episode
policies, memory inputs, task notes and numerical skills remain unchanged.

## Offline installation

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -e '.[dev]'
.venv/bin/python -m pytest -q
```

These commands need no API credentials, dataset, Vulkan or simulator. Pytest
collects `tests/` only, avoiding generated scripts under ignored run directories.
The optional `rmbench-perception` extra provides Python perception dependencies;
it does not install RMBench, its assets, CUDA or Vulkan. No lockfile is supplied:
record your resolved environment alongside a reproduction run.

## Separate simulator environments

Install each upstream benchmark and its assets using its own setup instructions.
Keep its compatible Python/CUDA stack separate from the lightweight environment.
The historical RoboMME simulator environment is no longer present on this machine,
so release verification is offline, not a renewed end-to-end simulator test.

The RoboMME episode runner imports `robomme` directly in the active Python
environment. Use the installed benchmark environment's Python for episode/sweep
commands below, with this checkout's `src` on `PYTHONPATH` if needed. The optional
SLURM launcher `scripts/run_gpu.sbatch` selects an environment prefix using
`ROBOMME_ENV`. Data locations are configured in the upstream installation; the
dataset extraction override is `ROBOMME_PREPROCESSED_ROOT` (see
[ARCHITECTURE.md](ARCHITECTURE.md)).

For RMBench, the upstream checkout is
<https://github.com/RoboTwin-Platform/RMBench>. Historical evaluated versions:

- RMBench: `7d1cdfc7661c273a7a5c5f6126e2d1a7f0a3f4b7`.
- XPolicyLab: `fa431ecd893ee706883e64fe5fe1464ec8cd928d`.
- Python 3.10, PyTorch 2.7.1+cu128, Transformers 4.57.6.

The package metadata targets Python 3.11+. The historical RMBench environment
instead imports this source through `PYTHONPATH`; do not force an editable package
installation into Python 3.10 or replace a working benchmark environment wholesale.
Its simulator, motion planner, SAM2 weights and GPU stack must already be installed.

```bash
export RMBENCH_ROOT=/path/to/RMBench
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
python scripts/check_rmbench_env.py --json
python scripts/install_rmbench_integration.py --rmbench-root "$RMBENCH_ROOT"
```

The installer manages only the `AgenticRoboMem` shim. The evaluated full RMBench
sweep uses ALOHA-agilex; the initial dual-Franka pilots are separate experiments.

For OpenRouter the existing default credential variable is `OPEN_ROUTER_KEY`.
The RMBench launcher reads `~/.config/robomem/env` itself. Direct RoboMME episode
and sweep commands require exported variables. Before any real RoboMME command,
load your existing external credential file in the same shell:

```bash
set -a
source "${ROBOMEM_SECRETS:-$HOME/.config/robomem/env}"
set +a
```

The portable sweep checks credential presence before writing any run artifacts;
it supports named `openrouter`/`abaka` routes and refuses conflicting
`ROBOMEM_BASE_URL`/`ROBOMEM_PROVIDER` overrides. Custom routing remains available
through the unchanged native episode runner. Dry runs do not read the credential
file or require a key. See [SECRETS.md](SECRETS.md); never put keys in YAML or Git.

## RoboMME held-out paired sweep

Use a fresh output root for each model/protocol. These two **dry runs** plan 320
episodes each; they do not create output directories, load credentials or call APIs.

```bash
python scripts/run_robomme_sweep.py \
  --out-root runs/heldout_gpt6 \
  --episode-start 10 --num-episodes 10 --control-history both \
  --model openai/gpt-6-astra --provider openrouter \
  --task-notes-file configs/robomme/repaired_prompt_notes_20261012.json \
  --executor verified-skills --max-tokens 3000 --max-decisions 30 \
  --formal --dry-run

python scripts/run_robomme_sweep.py \
  --out-root runs/heldout_opus55 \
  --episode-start 10 --num-episodes 10 --control-history both \
  --model anthropic/claude-opus-5.5 --provider openrouter --reasoning \
  --task-notes-file configs/robomme/repaired_prompt_notes_20261012.json \
  --executor verified-skills --max-tokens 3000 --max-decisions 30 \
  --formal --dry-run
```

After inspecting a plan and installing the simulator environment, remove
`--dry-run` to execute it with paid model calls. `--formal` satisfies the original
verified-skills test-split guard. GPT uses no explicit reasoning setting in this
RoboMME experiment; Opus forwards `reasoning: {enabled: true}`. Calls are stateless;
history is explicitly reconstructed, not retained in a hidden API session.

The new portable sweep runs sequentially and delegates to the unchanged episode
runner. The historical experiment used parallel, run-local dispatchers. The new
wrapper does not recreate their extra host audit bootstrap; native episode traces,
images, videos and summaries are still produced. Timing is therefore not an exact
reproduction of historical wall-clock throughput. Run legacy motion/host audits
separately when those checks are required; see [scripts/README.md](../scripts/README.md).

Each planned cell has one attempt. The manifest freezes source and notes hashes,
model, episode range and budgets. Resume skips both completed and incomplete
attempts, preserving failures; it never retries based on score. A missing native
summary is reported as a process error and may hide incurred charges. A completed
sweep means every cell was attempted or accounted for, not that every episode
succeeded. A changed protocol requires a new root. Unmanaged nonempty directories
are refused before metadata is written; do not reuse an old experiment root
produced by another dispatcher.

For a single episode (its final output directory must not already exist):

```bash
python scripts/run_multichoice_episode.py --task VideoUnmask --episode 10 \
  --out runs/new_single_episode --model openai/gpt-6-astra --provider openrouter \
  --control-history contact-sheet --executor verified-skills --formal \
  --task-notes-file configs/robomme/repaired_prompt_notes_20261012.json
```

Changing the sweep's episode start to 0 recreates the development index range,
not an untouched test split. Task-note ablation configs remain under
`configs/robomme/`; no held-out task-note ablation is reported here.

## RMBench three-condition sweep

Generate three local configs from the frozen ALOHA point-skill baseline. This
changes only condition identity, memory, held-out indices, repetition count,
source location and ports. Config generation does not start a model or simulator.

```bash
python - <<'PY'
import copy
from pathlib import Path
import yaml

base = yaml.safe_load(Path('configs/rmbench/all_tasks_point_aloha.yaml').read_text())
folder = Path('runs/heldout_rmbench_configs')
folder.mkdir(parents=True, exist_ok=True)
modes = ['symbolic_visual_memory', 'symbolic_memory', 'no_memory']
for index, mode in enumerate(modes):
    config = copy.deepcopy(base)
    config.update(name=mode, memory_mode=mode, seeds=list(range(10, 20)),
                  repetitions=1, port=6410 + index, agentic_robo_mem_root=str(Path.cwd()))
    path = folder / f'{mode}.yaml'
    with path.open('x') as stream:
        yaml.safe_dump(config, stream, sort_keys=False)
    print(path)
PY

python scripts/run_rmbench_sweep.py \
  --config runs/heldout_rmbench_configs/symbolic_visual_memory.yaml --dry-run
python scripts/run_rmbench_sweep.py \
  --config runs/heldout_rmbench_configs/symbolic_memory.yaml --dry-run
python scripts/run_rmbench_sweep.py \
  --config runs/heldout_rmbench_configs/no_memory.yaml --dry-run
```

Each plan has 100 cells: ten tasks × ten seed indices × one repetition.
For actual execution in the configured benchmark environment, replace `--dry-run`
with `--rmbench-root "$RMBENCH_ROOT" --run-root runs/heldout_rmbench`. The sweep
starts and manages its policy server. Run conditions sequentially unless you have
separately validated sufficient GPU capacity. Keep the three configs unchanged.

The frozen configuration has explicit GPT reasoning effort `medium`, a 3,000-token
output cap, a 200,000-token/$5/1,200-second per-episode budget, and fixed task call
caps. Grasp refinement is disabled. The expert feasibility check remains enabled;
requested index and actual accepted scene seed can differ. Preserve and compare
the actual seeds rather than assuming an index guarantees pairing. Recorded hangs
can be retried twice; semantic failures do not receive score-based retries. See
[RESULTS.md](RESULTS.md) for the three historical mismatches and four hung attempts.

## Outputs and limits

Raw runs are ignored by Git and remain local. Retain config snapshots, source
hashes, every attempt, provider usage records and actual seeds with a reproduction.
Do not sum cached per-event costs as if they were new API calls. Aggregate numbers
in [results/heldout_20261022.json](results/heldout_20261022.json) are historical
measurements, not a promise that a mutable API model will reproduce bit for bit.
