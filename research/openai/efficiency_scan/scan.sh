set -eo pipefail
exec 9</opt/quant-lab-v2/state/serial_worker.lock
flock -x 9
for f in "${SPORTS_ARCHIVE:-archive}"/pm_trades{,_cfb}/*.csv.gz;do
test ! -e /opt/quant-lab-v2/state/STOP
gzip -cd "$f"
done | LC_ALL=C awk -F, '{split($2,s,"-");c[s[1]"-"s[2]]++;if(s[2]~/^(nfl|nba|nhl|cbb|cfb)$/)print}END{for(k in c)print k,c[k] >"inventory"}'|gzip -1 > sports.gz
