#!/bin/bash
# Invoked as quant-lab in a clean environment by the evaluator. No scheduling here.
set -euo pipefail
umask 077
test "$(id -un)" = quant-lab
cd /opt/quant-lab-v2/data/artifacts/openai-independent-v4/forecast/code
test "$#" = 2
[[ $1 =~ ^(NHL|NBA|NCAAB)$ && $2 =~ ^[0-9]{4}-[0-9]{2}-[0-9]{2}$ ]]
test -s pins.json && test -z "${PYTHONOPTIMIZE:-}" || exit 2
sha256sum --check --status SHA256SUMS
b=../data/$1-$2
if [[ ! -e "$b/slate.json" ]]; then bash run.sh capture.py "$1" "$2" >&2; fi
test -s "$b/slate.json" || { echo 'No eligible slate' >&2; exit 3; }
if [[ ! -e "$b/predictions.csv" ]]; then bash run.sh predict.py "$1" "$2" >&2; fi
bash run.sh verify.py "$2" "$1"
