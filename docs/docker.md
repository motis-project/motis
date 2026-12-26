# Running MOTIS with Docker

A container image is published for every release at
`ghcr.io/motis-project/motis` (`linux/amd64` and `linux/arm64`).

| Tag        | Content                        |
|------------|--------------------------------|
| `latest`   | latest release                 |
| `2`, `2.x` | latest release of that version |
| `edge`     | latest build of `master`       |

The image contains the MOTIS binary at `/motis`, the tile profiles at
`/tiles-profiles` and the web UI at `/ui`. By default, it runs `motis server`
with `/data` as data directory on port `8080`.

## Quick Start

Download the Aachen dataset from the [Quick Start](../README.md#quick-start)
and run all commands in that folder:

```bash
wget https://github.com/motis-project/test-data/raw/aachen/aachen.osm.pbf
wget https://opendata.avv.de/current_GTFS/AVV_GTFS_Masten_mit_SPNV.zip
```

**1. Generate `config.yml`** in the current folder (`--user` lets the container
write it with your user's permissions):

```bash
docker run --rm --user "$(id -u):$(id -g)" -v "$PWD:/input" -w /input \
  ghcr.io/motis-project/motis:latest \
  /motis config /input/aachen.osm.pbf /input/AVV_GTFS_Masten_mit_SPNV.zip
```

**2. Import** into the volume `motis-data`:

```bash
docker run --rm -v "$PWD:/input:ro" -v motis-data:/data \
  ghcr.io/motis-project/motis:latest \
  /motis import -c /input/config.yml -d /data
```

**3. Start the server** at [http://localhost:8080](http://localhost:8080):

```bash
docker run --rm -p 8080:8080 -v motis-data:/data \
  ghcr.io/motis-project/motis:latest
```

## Notes

- Keep the data directory in a named volume: with Docker Desktop on macOS,
  importing into a bind mount fails with `unable to import: resize error`.
- Podman: replace `docker` with `podman`. Rootless Podman also needs
  `--userns=keep-id` in step 1.

## Docker Compose

After the import, the server can also be started with Docker Compose. Replace
`X` with the release to run (see the tags above), the same one that ran the
import:

```yaml
services:
  motis:
    image: ghcr.io/motis-project/motis:X
    ports:
      - "8080:8080"
    volumes:
      - motis-data:/data
    restart: unless-stopped

volumes:
  motis-data:
    external: true
```
