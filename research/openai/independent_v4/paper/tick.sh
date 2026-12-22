#!/bin/bash
# The evaluator owns the timer. Caller runs as quant-lab with no credentials.
set -eu
umask 077
test "$(id -un)" = quant-lab
cd /opt/quant-lab-v2/data/artifacts/openai-independent-v4/paper/code
exec 7>../data/tick.lock
flock -n 7 || exit 75
test ! -e /opt/quant-lab-v2/state/STOP
sha256sum --check --status SHA256SUMS
D=$(TZ=America/New_York date +%F)
status=0
bash run.sh grade.py || status=1
for s in NHL NBA NCAAB; do
  mode=$(bash run.sh due.py "$s" "$D") || { status=1; continue; }
  if [[ $mode == refresh ]];then
    bash run.sh refresh.py "$s" "$D" || { status=1; continue; }
  fi
  if [[ $mode != done && -d ../data/$s-$D ]];then
    bash run.sh scan.py "$D" "$s" || status=1
  fi
done
for day in "$D" "$(TZ=America/New_York date -d yesterday +%F)";do
  bash run.sh feed.py "$day" || status=1
done
exit "$status"
