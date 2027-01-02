#!/bin/bash
set -euo pipefail

MOTIS=$(realpath "$1")
ROOT=$(realpath "$(dirname "$0")/..")
WORK=$(dirname "$MOTIS")/pgo-training
DATA=https://github.com/motis-project/test-data.git

[ -d "$WORK" ] || git clone -q --depth 1 -b bern $DATA "$WORK"
cd "$WORK"
TIME=$(cat time)
DAY=${TIME%T*}

cat > config.yml << YAML
osm: bern.osm.pbf
tiles:
  profile: $ROOT/deps/tiles/profile/full.lua
street_routing: true
osr_footpath: true
geocoding: true
reverse_geocoding: true
limits:
  onetomany_max_many: 100000
timetable:
  first_day: $(date -d "$DAY - 1 day" +%F)
  num_days: 14
  with_shapes: true
  railviz: true
  canned_rt: true
  route_shapes:
    missing_shapes: true
    replace_shapes: true
  datasets:
    bern:
      path: bern.gtfs.zip
      default_bikes_allowed: true
      rt:
        - url: rt
        - url: alerts
    flex:
      path: bern-flex.gtfs.zip
gbfs:
  canned_gbfs: true
  feeds:
    sharing:
      url: dump_gbfs/sharing
YAML

rm -rf data
"$MOTIS" import
python3 "$ROOT/tools/pgo-training.py" discover $TIME
"$MOTIS" batch -q pgo-queries.txt -r responses.txt
python3 "$ROOT/tools/pgo-training.py" train $TIME
"$MOTIS" batch --rt --rt_day $DAY --gzip -q pgo-queries.txt -r /dev/null
