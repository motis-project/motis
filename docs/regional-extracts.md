# Regional timetable extracts

This page explains how to crop an imported timetable to one or more regions, i.e. to provide a timetable for offline routing.

An extract contains static timetable and forward geocoding data. It does not include street routing, tiles, reverse geocoding, trip shapes, or real-time data.

**Important**: The output can only be read by the **exact same MOTIS build** that created it. `tt.bin` is not a stable interchange format.

## Command line

Crop an imported timetable without reimporting its feeds:

```sh
./motis crop -d data -o regional -b 43.45,-80.35,43.65,-80.13
```

- `-b`: Bounding box as `minLat,minLon,maxLat,maxLon`. Repeat it for additional boxes.
- `--start` and `--end`: Optional service-day filter in ISO date-time format. Both must be set.
  The extract keeps the start and end UTC days, the days between them, and the preceding day for overnight trips.

The output directory contains `tt.bin`, `tags.bin`, forward geocoding data, and binary version metadata.

## HTTP API

Running an API server provides the same extract at `GET /api/v1/extract`:

```sh
curl -o regional.zip 'http://localhost:8080/api/v1/extract?min=43.45,-80.13&max=43.65,-80.35'
```

See the `extract` operation in the [OpenAPI specification](../openapi.yaml) for all parameters and response formats.

## Serving an extract

Create `regional/config.yml` in the extract directory, next to `tt.bin`:

```yaml
timetable:
  railviz: false
  with_shapes: false
  datasets:
    regional:
      path: ""
geocoding: true  # only if the extract includes geocoding data
```

MOTIS requires at least one named entry under `timetable.datasets`. Here,
`regional` is the dataset name. Leave `path` empty: it points to the source
feed during import, but the server loads `tt.bin` directly from the extract
directory.

Start the server with the extract as its data directory:

```sh
./motis server -d regional
```

## Crop behaviour and limitations

- Trips keep all stops between their first and last stop in the boxes, even if an intermediate stop is outside the boxes.
- GTFS Flex areas and fare leg join rules are dropped, even if they are present in the source timetable (the dev who implements this could be you!).
