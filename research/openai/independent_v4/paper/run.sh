#!/bin/bash
set -eu
umask 077
L=/opt/quant-lab-v2
R=$L/data/artifacts/openai-independent-v4
cd "$R/paper/code"
export O="$R/out" PYTHONPATH="$R/forecast/code:$L/data/artifacts/openai-independent-v3/code:$R/code" PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 POLYMARKET_LIVE_TRADING=0
test ! -e "$L/state/STOP"
exec 9>"../data/paper.lock"
flock -w 40 9
if [[ "$1" = refresh.py ]]; then exec 8<"$L/state/serial_worker.lock"; flock -w 120 8; fi
exec nice -n 16 "$L/venv/bin/python" -u "$@"
