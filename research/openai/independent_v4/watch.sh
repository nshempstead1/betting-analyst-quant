#!/bin/bash
set -eu
# Bounded research session. STOP is honored between observations.
for ((i=0;i<672;i++)); do
 test ! -e /opt/quant-lab-v2/state/STOP || exit 0
 bash run.sh observe.py
 for ((j=0;j<30;j++)); do
  test ! -e /opt/quant-lab-v2/state/STOP || exit 0
  sleep 30
 done
done
