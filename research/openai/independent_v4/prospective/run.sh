#!/bin/bash
set -eu
umask 077
L=/opt/quant-lab-v2
R=$L/data/artifacts/openai-independent-v4
cd "$R/forecast/code"
export O="$R/out" PYTHONPATH="$L/data/artifacts/openai-independent-v3/code:$R/code" PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 POLYMARKET_LIVE_TRADING=0
case "$1" in
 capture.py|verify.py) ;;
 predict.py) exec 8<"$L/state/serial_worker.lock"; flock -x 8;;
 *) exit 2;;
esac
test ! -e "$L/state/STOP"
exec nice -n 16 "$L/venv/bin/python" -u "$@"
