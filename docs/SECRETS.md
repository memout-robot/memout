# Credential configuration

Tracked configs contain only the **name** of the credential variable, never its
value. `APIModel` reads the value from the process environment at call time.
Keep real credentials outside the repository, normally in
`~/.config/robomem/env`, and restrict that file to the owner (`chmod 600`).
The optional `ROBOMEM_SECRETS` variable selects a different external env file.
Never paste a real key into a config, a command committed to Git, or a run log.

## Which launcher loads the file?

- RMBench launchers use the existing env-file loader. Variables already present
  in the process environment take precedence over file defaults.
- `scripts/run_gpu.sbatch` sources the file in its shell before selecting the
  simulator environment. It works with SLURM and a GPU workstation.
- Direct RoboMME episode and sweep commands require exported environment
  variables. Load the file in the same shell before real execution:

```bash
set -a
source "${ROBOMEM_SECRETS:-$HOME/.config/robomem/env}"
set +a
```

Shell `source` follows normal shell assignment semantics, including replacing a
variable if the file assigns it. The portable RoboMME sweep checks for its key
before creating any run artifacts. Its dry-run mode does not load credentials.

## Providers

| Native `--provider` | Default API URL | Default credential variable |
| --- | --- | --- |
| `openrouter` | `https://openrouter.ai/api/v1` | `OPEN_ROUTER_KEY` |
| `abaka` | `https://app-us.ppapi.ai/v1` | `ABAKA_API_KEY` |
| `auto` | Selects a provider with a key present | Depends on the selected provider |

The native model layer also accepts `ROBOMEM_PROVIDER`, `ROBOMEM_BASE_URL` and
`ROBOMEM_KEY_ENV` overrides for other OpenAI-compatible endpoints. These overrides
take precedence over the native provider argument. For example, a custom gateway
can set `ROBOMEM_BASE_URL=https://example.invalid/v1` and
`ROBOMEM_KEY_ENV=ROBOMEM_API_KEY`, with the credential in `ROBOMEM_API_KEY`.

The portable reproduction sweep deliberately accepts named providers only and
refuses overrides that would route to another endpoint. This prevents an
experiment root from silently mixing providers on resume. Custom routes remain
available through the unchanged native episode interface.

## Rotate credentials

Update the external file or exported variable. Revoke a compromised key at the
provider before replacing it. The ignore patterns for `.env*`, `*.key` and
`*.pem` are a backup against stray copies, not a substitute for keeping secrets
outside the checkout. If a credential was ever committed, ignoring it afterward
does not remove it from Git history.
