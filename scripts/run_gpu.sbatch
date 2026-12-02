#!/bin/bash
#SBATCH --job-name=robomem
#SBATCH --output=logs/slurm/%x-%j.out
#SBATCH --error=logs/slurm/%x-%j.err
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#
# Generic wrapper for both Slurm and a GPU workstation. Everything after the
# script name is run with a Python environment that can import RoboMME.
#
#   sbatch scripts/run_gpu.sbatch scripts/check_env.py
#   sbatch scripts/run_gpu.sbatch scripts/legacy/swingx_session.py --session runs/session
#   bash scripts/run_gpu.sbatch scripts/check_env.py
#
# The simulator needs a real Vulkan driver; the login node has none, so every
# rendering step has to go through here.

set -euo pipefail

# Credentials live outside the repo, so no .gitignore rule has to hold for them
# to stay out of git. See docs/SECRETS.md.
SECRETS=${ROBOMEM_SECRETS:-$HOME/.config/robomem/env}
# shellcheck disable=SC1090
[ -f "$SECRETS" ] && . "$SECRETS"

REPO_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
if [ -n "${ROBOMME_ENV:-}" ]; then
    ENV=$ROBOMME_ENV
else
    ENV=""
    for candidate in \
        "$REPO_ROOT/.venv" \
        "$HOME/repos/memprobe/external/robomme/.venv" \
        "$HOME/.conda/envs/robomme"
    do
        if [ -x "$candidate/bin/python" ] && \
           "$candidate/bin/python" -c 'import robomme' >/dev/null 2>&1; then
            ENV=$candidate
            break
        fi
    done
fi

if [ -z "$ENV" ]; then
    echo "No Python environment capable of importing robomme was found." >&2
    echo "Set ROBOMME_ENV in $SECRETS to the environment prefix." >&2
    exit 2
fi
if [ "$#" -eq 0 ]; then
    echo "usage: $0 SCRIPT.py [ARGS...]" >&2
    exit 2
fi

cd "${SLURM_SUBMIT_DIR:-$REPO_ROOT}"

echo "host=$(hostname) job=${SLURM_JOB_ID:-none} python=${ENV}/bin/python"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

exec "${ENV}/bin/python" "$@"
