#!/usr/bin/env bash
set -euo pipefail

here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
model=${1:?Usage: run.sh bert|gpt2|bloom|roberta [options]}
shift
case "$model" in
    bert) entry="$here/bert/run_squad_ds_z3_bert_10B_asym.py" ;;
    gpt2) entry="$here/gpt2/run_clm_no_trainer_deepspeed_layer_10B_asym.py" ;;
    bloom) entry="$here/bloom/run_clm_no_trainer_bloom_ds_asym.py" ;;
    roberta) entry="$here/roberta/run_mlm_no_trainer_roberta_ds_asym.py" ;;
    *) printf 'Unknown model: %s\n' "$model" >&2; exit 2 ;;
esac
python=${ASYMCHECK_PYTHON:-"$HOME/miniconda3/envs/py314/bin/python"}
if [[ -z "${ASYMCHECK_PYTHON:-}" && ! -x "$python" ]]; then
    python=python3
fi
exec "$python" -m torch.distributed.run --standalone \
    --nproc-per-node="${ASYMCHECK_GPUS:-1}" "$entry" --asymcheck "$@"
