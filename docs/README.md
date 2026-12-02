# Documentation

Start with the current documents below. Dated reports and early designs are
preserved separately; they are evidence of development, not setup instructions.

| Document | Use it for |
| --- | --- |
| [REPRODUCING.md](REPRODUCING.md) | Lightweight installation, separate simulator environments, exact evaluation plans |
| [ARCHITECTURE.md](ARCHITECTURE.md) | Evaluated control paths, memory boundaries, privileged components and source map |
| [RESULTS.md](RESULTS.md) | Frozen held-out results, provenance, failures, pairing limits and cost |
| [Result JSON](results/heldout_20261022.json) | Small historical aggregates without raw model responses |
| [SECRETS.md](SECRETS.md) | Credential export/loading and provider routing |
| [Command index](../scripts/README.md) | Supported commands, developer checks and tool migration |
| [Configuration index](../configs/README.md) | Evaluated configs versus earlier pilots |
| [CONTRIBUTING.md](../CONTRIBUTING.md) | Offline checks and experiment-preservation rules |
| [Historical archive](archive/README.md) | Earlier experiments, debugging evidence and completed plans |

Raw runs, datasets, model weights and upstream benchmark installations are not
part of this checkout. The current release was verified offline, without a new
full simulator evaluation; see the reproduction guide for that limitation.
