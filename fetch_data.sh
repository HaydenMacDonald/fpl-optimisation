#!/usr/bin/env bash
# Downloads historical FPL seasons from vaastav/Fantasy-Premier-League.
# Usage: ./fetch_data.sh [season ...]   (default: 2022-23 2023-24)
set -e
SEASONS=${@:-"2022-23 2023-24"}
BASE="https://raw.githubusercontent.com/vaastav/Fantasy-Premier-League/master/data"
for s in $SEASONS; do
  mkdir -p "data/$s"
  for f in "gws/merged_gw.csv" "fixtures.csv" "teams.csv" "players_raw.csv"; do
    echo "fetching $s/$f"
    curl -sfL "$BASE/$s/$f" -o "data/$s/$(basename $f)"
  done
done
