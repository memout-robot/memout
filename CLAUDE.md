# CLAUDE.md

Guidance for Claude Code when working in this repository.

## Language

Chinese is allowed in exactly two places:

1. Conversation with the user.
2. Design documents under `docs/`.

**Everything else in the repository is English**, with no exceptions:

- code, comments, docstrings
- README files (including `scripts/README.md`) -- a README is not a design document
- config files and their comments
- commit messages and PR descriptions
- test names, log messages, CLI output, error strings
- file and directory names

## What this repository is

A harness that plugs robot memory methods into existing benchmarks. It owns
interfaces, the execution loop, caching, traces and eval aggregation. It does
**not** contain benchmarks, policies, or method implementations that already
live elsewhere -- those are pulled in as adapters and plugins.

Do not reimplement upstream code here. Benchmark environment setup is documented
in `docs/REPRODUCING.md`; current execution boundaries are in `docs/ARCHITECTURE.md`.

## Where the method goes

A new memory method is a `MemoryStore` subclass in `src/robomem/memory/`, and
nothing else should need to change. If a change to another layer seems
necessary, that is a signal the interface is wrong -- raise it rather than
working around it.

Respect the three timescales (see `docs/archive/development/DESIGN.md` section 5):

- `write()` runs every control step and must be cheap. No LLM calls.
- `read()` is the inline fast path. No multi-turn reasoning.
- `flush()` is background sleep-time compute. Expensive agentic work goes here.

## Conventions

- Python 3.11, `uv` for environments, YAML config with `--set` overrides. Not hydra.
- Every LLM / VLM / embedding call goes through the content-addressed `DiskCache`.
- Every run writes one directory under `runs/`: config snapshot, trace, results, summary.
- Caches and datasets belong on netscratch, never under `$HOME`.
- Stubs are fine, but a stub must document why it exists and what it will do.
