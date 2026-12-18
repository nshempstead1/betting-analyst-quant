set -eo pipefail
exec 9</opt/quant-lab-v2/state/serial_worker.lock
flock -x 9
test ! -e /opt/quant-lab-v2/state/STOP
gzip -cd sports.gz|LC_ALL=C grep -E ',tsc-(nfl|cfb)-.*-total-[0-9]+pt5,'|sed 's/-total-/-/'|gzip -1 >extra.gz
