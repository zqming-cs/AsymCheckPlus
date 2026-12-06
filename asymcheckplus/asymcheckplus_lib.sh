#!/usr/bin/env bash
set -euo pipefail

here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
python=${ASYMCHECK_PYTHON:-"$HOME/miniconda3/envs/py314/bin/python"}
if [[ -z "${ASYMCHECK_PYTHON:-}" && ! -x "$python" ]]; then
    python=python3
fi
exec "$python" -m pip install -e "$here/../asymcheck" -e "$here" "$@"
