# Historical archive

These records preserve development evidence and earlier experimental protocols.
They are not current setup instructions. Results, embodiments, task notes, retry
rules and defaults can differ from the frozen held-out evaluation.

| Location | Contents |
| --- | --- |
| `reports/` | Early experiment reports, failure investigations, generated-code development/acceptance evidence and the previous combined script guide |
| `development/DESIGN.md` | Initial generic harness design; some interfaces remain scaffolds |
| `development/plans/`, `development/specs/` | Completed development and initial release plans/designs |

Historical command strings and raw artifact locations are retained as records of
the original runs. Private run files are not bundled; references to them do not
imply they can be downloaded from this checkout. Use the associated Git revision
to inspect an old implementation. Moved pilot scripts now live in
`scripts/legacy/` or `scripts/diagnostics/`, with replacements listed in the
[current command index](../../scripts/README.md).

For present behavior, use [the documentation index](../README.md),
[reproduction guide](../REPRODUCING.md) and [held-out results](../RESULTS.md).

Some unchanged source/config comments still name the documents' original paths.
Use this mapping when following those historical references:

| Original path | Current location |
| --- | --- |
| `docs/DESIGN.md` | `docs/archive/development/DESIGN.md` |
| Completed `docs/superpowers/plans/2026-*.md` | `docs/archive/development/plans/` |
| Completed `docs/superpowers/specs/2026-*.md` | `docs/archive/development/specs/` |
| Dated reports and original controller docs at `docs/` | `docs/archive/reports/` |
