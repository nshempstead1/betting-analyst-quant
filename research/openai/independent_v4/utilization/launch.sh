#!/bin/bash
set -eu
umask 077
test "$(id -un)" = quant-lab
cd /opt/quant-lab-v2/data/artifacts/openai-utilization/u02/code
V=/opt/quant-lab-v2/data/artifacts/openai-independent-v4
export PYTHONPATH="$V/paper/code:$V/forecast/code:$V/code"
export O=/opt/quant-lab-v2/data/artifacts/openai-utilization/u02/out
exec 7>"$O/live.lock"
flock -w 120 7
exec bash run.sh "$@"
