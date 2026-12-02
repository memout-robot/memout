# Contributing

Begin with [the architecture](docs/ARCHITECTURE.md),
[configuration index](configs/README.md) and [command index](scripts/README.md).
Use English for code, comments, CLI messages, configs and current documentation.

## Offline checks

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -e '.[dev]'
.venv/bin/python -m pytest -q
uv build --wheel
git diff --check
```

The pytest suite does not require a simulator or paid API calls. It includes
subprocess checks with small offline episode replacements. A passing suite does
not establish GPU/simulator compatibility or task success. Use the separate
benchmark environment for live evaluation, following [REPRODUCING.md](docs/REPRODUCING.md).
API/network probes and simulator smoke checks are opt-in commands.

## Preserve experiment identity

- Keep the evaluated prompt, notes, memory and robot skills frozen when comparing
  conditions. Version a deliberate method change as a new experiment.
- Preserve all attempts, native failures, usage and actual simulator seeds. Do
  not rerun semantic failures to improve a reported score.
- Separate agent selection errors from numerical execution failures using traces
  and physical checks. Native success alone is not a complete motion audit.
- Keep raw runs and upstream assets out of Git. Never edit an old manifest to
  bypass source/protocol compatibility checks; use a fresh output root.
- Distinguish RoboMME's removal of past control images from RMBench's removal of
  historical model input. Retained simulator geometry and expert feasibility
  checks must remain disclosed.

## Repository organization

Formal entrypoints stay under `scripts/`; early pilots are in `scripts/legacy/`
and early motion probes in `scripts/diagnostics/`. Preserve those tools for
provenance, but do not add new public workflows to the legacy directory. Current
docs belong at `docs/`; completed reports and plans go under `docs/archive/`.
The archive's old commands refer to their historical revisions.

Do not add benchmark implementations, datasets, model checkpoints, credentials
or machine-specific absolute defaults to this repository. Use the upstream
benchmark and configure its location locally.
