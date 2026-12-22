<p align="center"><img src="logo.svg" width="196" height="196"></p>

> [!TIP]
> :sparkles: Join the international MOTIS community at [**motis:matrix.org**](https://matrix.to/#/#motis:matrix.org)

MOTIS stands for **M**odular **O**pen **T**ransportation **I**nformation **S**ystem.
It is an open-source software platform designed to facilitate
efficient planning and routing in multi-modal transportation systems.
Developed to handle _large-scale_ transportation data,
MOTIS integrates various modes of transport -
such as walking, cycling, sharing mobility (e-scooters, bike sharing, car
sharing), and public transport -
to provide optimized routing solutions.

MOTIS currently supports the following input formats:

- (One) **OpenStreetMap `osm.pbf`** file for the street network, addresses, indoor-routing, etc.
- (Multiple) **GTFS, NeTEx** (including GTFS Flex and GTFS Fares v2) feeds for static timetables
- (Multiple) **GTFS-RT, SIRI-ET, SIRI-SX, SIRI-FM, VDV 454 AUS** feeds for real-time updates (delays, cancellations, track changes, service alerts)
- (Multiple) **GBFS** feeds for sharing mobility (including geofencing, station status, vehicle availability)

MOTIS provides an easy-to-use **REST API** (JSON via HTTP) with
an [**OpenAPI specification**](https://redocly.github.io/redoc/?url=https://raw.githubusercontent.com/motis-project/motis/refs/heads/master/openapi.yaml) ([source](openapi.yaml))
that allows you to generate clients for your favorite programming language. You may also directly use the pre-generated [JS client](https://www.npmjs.com/package/@motis-project/motis-client). Some more available client libraries are listed [over at Transitous](https://transitous.org/api/).

Also checkout [**Transitous**](https://transitous.org), which operates a MOTIS instance with global coverage (as far as available) at [api.transitous.org](https://api.transitous.org).
Please make sure to read the [Usage Policy](https://transitous.org/api/) before integrating this endpoint into your app.

# Features

> [!NOTE]  
> :rocket: MOTIS is optimized for **high performance** with **low memory usage**.
>
> This enables _planet-sized_ deployments on affordable hardware.

MOTIS is a swiss army knife for mobility and comes with all features you need for a next generation mobility platform:

- **routing**: one mode walking, bike, car, sharing mobility / combined modes
- **geocoding**: multi-language address and stop name completion with fuzzy string matching and resolution to geo coordinates
- **reverse geocoding**: resolving geo coordinates to the closest address
- **tile server**: background map tiles

MOTIS uses efficient traffic day bitsets that allows efficient loading of **full year timetables**!
Loading one year of timetable doesn't take much more RAM than loading one month.

Features can be turned on and off as needed.

# Quick Start

- Create a folder with the following files.
- Download MOTIS from
  the [latest release](https://github.com/motis-project/motis/releases) and
  extract the archive.
- Download a OpenStreetMap dataset as `osm.pbf` (e.g.
  from [Geofabrik](https://download.geofabrik.de/)) and place it in the folder
- Download one or more GTFS datasets and place them in the folder

```bash
./motis config my.osm.pbf gtfs.zip  # generates a minimal config.yml
./motis import                      # preprocesses data
./motis server                      # starts a HTTP server on port 8080
```

This will preprocess the input files and create a `data` folder.
After that, it will start a server.

> [!IMPORTANT]
> Ensure a valid timetable is used. If the timetable is outdated, it will not contain any trips to consider for upcoming dates.

This script will execute the steps described above for a small dataset for the city of Aachen, Germany:

**Linux / macOS**

```bash
# set TARGET to linux-arm64, macos-arm64, ... to fit your setup
# see release list for supported platforms
TARGET="linux-amd64"
wget https://github.com/motis-project/motis/releases/latest/download/motis-${TARGET}.tar.bz2
tar xf motis-${TARGET}.tar.bz2
wget https://github.com/motis-project/test-data/raw/aachen/aachen.osm.pbf
wget https://opendata.avv.de/current_GTFS/AVV_GTFS_Masten_mit_SPNV.zip
./motis config aachen.osm.pbf AVV_GTFS_Masten_mit_SPNV.zip
./motis import
./motis server
```

**Windows**

Enter the lines in PowerShell:

```pwsh
Invoke-WebRequest https://github.com/motis-project/motis/releases/latest/download/motis-windows.zip -OutFile motis-windows.zip
Expand-Archive motis-windows.zip
cd .\motis-windows\
Invoke-WebRequest https://github.com/motis-project/test-data/raw/aachen/aachen.osm.pbf -OutFile aachen.osm.pbf
Invoke-WebRequest https://opendata.avv.de/current_GTFS/AVV_GTFS_Masten_mit_SPNV.zip -OutFile AVV_GTFS_Masten_mit_SPNV.zip
./motis config aachen.osm.pbf AVV_GTFS_Masten_mit_SPNV.zip
./motis import
./motis server
```

# Documentation

## Regional offline timetables

Crop an imported timetable without reimporting its feeds:

```sh
motis crop -d data -o regional -b 43.45,-80.35,43.65,-80.13
```

Repeat `-b` for additional boxes (`minLat,minLon,maxLat,maxLon`). The CLI
accepts an optional `--buffer` in metres and a paired `--start` and `--end`
in ISO date-time format. The service-day filter keeps the start and end UTC
days, the days between them, and the preceding day for overnight trips.

The equivalent HTTP request is
`GET /api/v1/extract?min=43.45,-80.13&max=43.65,-80.35`. Repeat `min` (lower
right) and `max` (upper left) in matching order. Use `startTime` and `endTime`
for the optional service-day filter. There is no HTTP buffer parameter:
enlarge the requested boxes on the client.

The CLI writes `tt.bin`, `tags.bin`, forward geocoding data, and binary
version metadata. HTTP returns those files in a ZIP when source geocoding
data is available, and otherwise returns a raw `tt.bin`. Use `format=zip`
to explicitly request a ZIP or `format=tt` to always get just the timetable.
The HTTP geocoder is rebuilt against the extracted stops and indexes transit
stops only. The CLI geocoder is rebuilt against the extracted stops, using
the original OSM address index if it is available; otherwise, it indexes
transit stops only. The OSM address index itself is not geographically
cropped. Neither extract includes importer filenames or source line numbers.
Agencies, route IDs, attributes, areas, and ticketing links that no kept trip
or stop uses are removed, as are the fares and tags of feeds with no service
left in the boxes.

Use the **exact same MOTIS build** to read the output. Extracts use the same
binary layout as imported data, but zero their padding and unused storage
bytes, so the CLI and HTTP produce identical `tt.bin` and `tags.bin` files for
the same boxes. `tt.bin` is not a stable interchange format. To serve the
output with MOTIS, supply your own `config.yml` with at least one timetable
dataset entry, `railviz: false`,
`with_shapes: false`, and `geocoding: true` if the geocoder files were
included. The extract does not
include street routing, tiles, reverse geocoding, trip shapes, or real-time
data.

Runs retain the stops between their first and last in-box stops, even if an
intermediate stop is outside the boxes. Station parents are also retained.
Transfer rules are retained when their stops and applicable trip qualifiers
survive the crop. Trimmed trips lose their original stop sequence numbers.
Flex service and fare leg join rules are dropped, and the translation and
string pools are not compacted.

## Developer Setup

Build MOTIS from source:

- [for Linux](docs/linux-dev-setup.md)
- [for Windows](docs/windows-dev-setup.md)
- [for macOS](docs/macos-dev-setup.md)

Set up a server using your build:

- [for Linux](docs/dev-setup-server.md)

MOTIS uses [pkg](https://github.com/motis-project/pkg) for dependency management.
See its [README](https://github.com/motis-project/pkg/blob/master/README.md) for how to work with it.

## Configuration

- [Advanced Setups](docs/setup.md)

## Contributing

- Please open an issue to discuss major changes or features before you invest a lot of time working on them.
- Feel free to join the MOTIS developer meeting every Friday at 2 PM in our [BBB room](https://tu-darmstadt.heconf.de/r?room=motis).
- Communication intended to be read by humans on any channel (Matrix, Issues, PRs, etc.) should be written by humans, not by AI.
