#!/usr/bin/env bash
# Optional. Run only in private scratch space where provider permissions allow.
set -euo pipefail
umask 077
base=https://github.com/sportsdataverse/sportsdataverse-data/releases/download
for year in 2025 2026 2027; do
  for source in pbp/play_by_play player_boxscores/player_box; do
    file="${source#*/}_$year.parquet"
    if [[ ! -e "$file" ]]; then
      tmp=$(mktemp)
      curl -qfsSL --retry 2 "$base/espn_mens_college_basketball_${source%/*}/$file" -o "$tmp"
      mv "$tmp" "$file"
    fi
  done
done
sha256sum -c "$(dirname "$0")/reports/public.sha256"
