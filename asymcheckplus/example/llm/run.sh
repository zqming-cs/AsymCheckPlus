#!/usr/bin/env bash
set -euo pipefail

here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
model=${1:?Usage: run.sh bert|gpt2|bloom|roberta [options]}
shift
case "$model" in
    bert|gpt2|bloom|roberta) ;;
    *) printf 'Unknown model: %s\n' "$model" >&2; exit 2 ;;
esac
python=${ASYMCHECK_PYTHON:-"$HOME/miniconda3/envs/py314/bin/python"}
if [[ -z "${ASYMCHECK_PYTHON:-}" && ! -x "$python" ]]; then
    python=python3
fi
exec "$python" -m torch.distributed.run --standalone \
    --nproc-per-node="${ASYMCHECK_GPUS:-1}" "$here/train_asymcheckplus.py" --model "$model" "$@"
