#!/bin/bash
# Entry point for the evaluator only. No local timer.
set -eu
umask 077
test "$(id -un)" = quant-lab
cd /opt/quant-lab-v2/data/artifacts/openai-utilization/u02/code
exec 6>../out/cycle.lock
flock -n 6 || exit 75
sha256sum -c --status U02.SHA256SUMS
D=$(TZ=America/New_York date +%F)
status=0
bash launch.sh settle.py || status=1
for s in NCAAB NHL NBA NFL NCAAF; do
  for d in "$D" $(find ../out/live -mindepth 1 -maxdepth 1 -type d -name "$s-20??-??-??" -printf '%f\n' | cut -d- -f2- | awk -v today="$D" '$1>today'); do
    mode=$(bash launch.sh cadence.py "$s" "$d") || { status=1; continue; }
    if [[ "$mode" = refresh ]];then
      bash launch.sh daily.py "$s" "$d" 8ce65e377a4dd969faac6b2460fa357a37957b42 || { status=1; continue; }
      mode=$(bash launch.sh cadence.py "$s" "$d") || { status=1; continue; }
    fi
    if [[ "$mode" = scan ]]; then
      bash launch.sh plays.py "$s" "$d" || status=1
    fi
  done
done
exit "$status"
