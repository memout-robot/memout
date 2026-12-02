# Public repository layout

The user requested further cleanup after the initial main integration. Continue
inline without another design-approval exchange. The evaluated method is frozen.

Move early SwingX pilots and superseded ablation runners into `scripts/legacy/`,
and early simulator probes into `scripts/diagnostics/`. Keep formal evaluation,
installation and current audit commands at their existing paths. Extract their
shared task-name constants so a supported sweep does not import a legacy runner.
Historical CLI paths move intentionally; document their replacements rather than
leaving duplicate implementations or a layer of compatibility wrappers.

Move dated development reports and completed design/plan records under
`docs/archive/`, retaining their historical claims and commands as snapshots.
Provide current architecture, configuration and contributor indexes. Update live
links and internal code references; preserve raw runs, result values, full notes,
memory, prompts, skills and original episode runners. Remove personal absolute
path fallbacks from the supported launcher and dataset utility; require explicit
environment configuration while retaining standard home-relative discovery.

Alternatives considered: only adding index pages leaves the clutter in place;
moving every script/config would unnecessarily disturb evaluated entrypoints.
This bounded organization change separates the early work while preserving the
supported execution surface. No full simulator install, paid API evaluation,
website deployment, licensing choice or remote push is in scope. Merge locally
into main after offline verification and a fresh read-only review.
