#!/bin/bash
set -eu
umask 077
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 POLYMARKET_LIVE_TRADING=0 PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0
L=/opt/quant-lab-v2
export PYTHONPATH="$O/../code"
if [[ $1 == wait_for_archive.py ]]; then exec nice -n 16 "$L/venv/bin/python" -u "$@";fi
exec 8<"$L/state/serial_worker.lock"
flock -x 8
test ! -e "$L/state/STOP"
exec nice -n 16 "$L/venv/bin/python" -u "$@"
