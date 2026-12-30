# Regional timetable extracts

MOTIS can crop an imported timetable to one or more regions for offline routing.

An extract contains static timetable and forward geocoding data. It does not include street routing, tiles, reverse geocoding, trip shapes, or real-time data.

> [!IMPORTANT]
> Use the same MOTIS build to create and read the extract. The `tt.bin` format is not stable and can change between builds.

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

Use `GET /api/v1/extract` to download a regional timetable from a MOTIS API server.

```sh
curl -o regional.zip 'http://localhost:8080/api/v1/extract?min=43.45,-80.13&max=43.65,-80.35&format=zip'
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

MOTIS requires at least one entry under `timetable.datasets`. You can leave
`path` empty because the server loads the timetable directly from `tt.bin`
in the extract directory. In this example, `regional` is the dataset name.

Start the server with the extract as its data directory:

```sh
./motis server -d regional
```

## Crop behaviour and limitations

- Trips keep all stops between their first and last stop in the boxes, even if an intermediate stop is outside the boxes.
- The extract omits GTFS Flex areas and fare leg join rules, even if they exist in the source timetable (the dev who implements this could be you!).