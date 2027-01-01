#!/bin/bash
set -euo pipefail

MOTIS=$(realpath "$1")
ROOT=$(realpath "$(dirname "$0")/..")
WORK=$(dirname "$MOTIS")/pgo-training
GTFS=AVV_GTFS_Masten_mit_SPNV.zip
DAY=2026-06-10

mkdir -p "$WORK"
cd "$WORK"
wget -nv -N https://github.com/motis-project/test-data/raw/aachen/aachen.osm.pbf
wget -nv -N https://github.com/motis-project/test-data/raw/aachen/$GTFS

cat > config.yml << YAML
osm: aachen.osm.pbf
tiles:
  profile: $ROOT/deps/tiles/profile/full.lua
street_routing: true
osr_footpath: true
geocoding: true
reverse_geocoding: true
timetable:
  first_day: 2026-06-01
  num_days: 365
  with_shapes: true
  railviz: true
  route_shapes:
    missing_shapes: true
    replace_shapes: true
  datasets:
    avv:
      path: $GTFS
      rt:
        - url: rt
YAML

"$MOTIS" import
python3 "$ROOT/tools/pgo-training.py" discover $DAY
"$MOTIS" batch -q pgo-queries.txt -r responses.txt
python3 "$ROOT/tools/pgo-training.py" train $DAY
"$MOTIS" batch --rt --rt_day $DAY --gzip -q pgo-queries.txt -r /dev/null
