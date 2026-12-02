# Reproducible code cleanup for main

The user authorized cleaning the existing code and merging locally to main,
without website work or another design-approval exchange. Integrate the frozen
RoboMME and RMBench implementations, make the paper-facing entrypoints usable,
and document their limits honestly. Do not retune a model, alter task notes,
change robot skills, rerun paid evaluations, publish a website, change repository
visibility, choose a new legal license, or push a shared branch.

## Approach

Use a dedicated release branch based on main. Merge the two existing evaluation
branches without rewriting their history, preserving both benchmark paths.
Keep old diagnostic tools available but identify them as legacy rather than
presenting them as the reproduction route. Add a small portable RoboMME sweep
entrypoint if the old sweeps cannot run verified-skills safely; reuse the existing
RMBench sweep. Put setup, commands, results and limitations in English docs.

A large package refactor risks changing the evaluated method. Publishing the
current main alone omits the formal implementations. Neither fits this request.

## Acceptance

- Both benchmark implementations and their original tests coexist on main.
- Dry-run reproduction plans need neither API credentials nor simulators and
  select the same episode indices, notes, model settings and budgets as reported.
- Failed and interrupted episodes cannot silently disappear or be retried by
  the new RoboMME release launcher. Existing RMBench retry behavior is disclosed.
- README describes current support, not the old single-task prototype.
- Frozen methods, raw runs and old evaluation worktrees remain untouched.
- No real credentials, data dumps, machine-specific run artifacts or invented
  paper citation/license metadata are added to the tracked release.
- Full offline tests, CLI smoke checks, package build, and a fresh code review
  pass before the user-authorized local merge. No external push is authorized.
