#!/bin/bash
set -eu
umask 077
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 POLYMARKET_LIVE_TRADING=0
exec 8</opt/quant-lab-v2/state/serial_worker.lock
flock -x 8
test ! -e /opt/quant-lab-v2/state/STOP
exec nice -n 16 /opt/quant-lab-v2/venv/bin/python -u "$@"
