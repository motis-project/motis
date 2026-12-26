# Running MOTIS with Docker

A container image is published for every release at
`ghcr.io/motis-project/motis` (`linux/amd64` and `linux/arm64`).
Pulling it does not require authentication.

| Tag        | Content                         |
|------------|---------------------------------|
| `latest`   | latest release                  |
| `2`, `2.x` | latest release of that version  |
| `edge`     | latest build of `master`        |

Inside the image, the MOTIS binary is located at `/motis`, the tile profiles at
`/tiles-profiles` and the web UI at `/ui`. By default, the container runs
`motis server` with `/data` as data directory and exposes port `8080`.

## Quick Start

The following example uses the Aachen dataset from the
[Quick Start](../README.md#quick-start). Run all commands in a folder that
contains the input files:

```bash
wget https://github.com/motis-project/test-data/raw/aachen/aachen.osm.pbf
wget https://opendata.avv.de/current_GTFS/AVV_GTFS_Masten_mit_SPNV.zip
```

**1. Generate `config.yml`**

```bash
docker run --rm --user "$(id -u):$(id -g)" -v "$PWD:/input" -w /input \
  ghcr.io/motis-project/motis:latest \
  /motis config aachen.osm.pbf AVV_GTFS_Masten_mit_SPNV.zip
```

The generated config references the tile profile with a relative path
(`tiles-profiles/full.lua`). Inside the container, the profiles are located at
`/tiles-profiles`, so the path has to be made absolute:

```bash
docker run --rm --user "$(id -u):$(id -g)" -v "$PWD:/input" -w /input \
  ghcr.io/motis-project/motis:latest \
  sed -i 's|profile: tiles-profiles/|profile: /tiles-profiles/|' config.yml
```

**2. Import**

The import reads the input files from the current folder and writes the
preprocessed data to the volume `motis-data`:

```bash
docker run --rm -v "$PWD:/input:ro" -v motis-data:/data -w /input \
  ghcr.io/motis-project/motis:latest \
  /motis import -d /data
```

**3. Start the server**

```bash
docker run --rm -p 8080:8080 -v motis-data:/data \
  ghcr.io/motis-project/motis:latest
```

MOTIS is now available at [http://localhost:8080](http://localhost:8080).

## Notes

- Use a named volume (as above) instead of a bind mount for the data directory.
  With Docker Desktop on macOS, importing into a bind mounted folder fails
  with `unable to import: resize error`.
- `--user "$(id -u):$(id -g)"` lets the container write `config.yml` to the
  bind mounted folder with your user's permissions.
- The commands also work with Podman (replace `docker` with `podman`). With
  rootless Podman, add `--userns=keep-id` to the commands that use `--user`,
  otherwise `config.yml` cannot be written.

## Docker Compose

After the import, the server can also be started with Docker Compose:

```yaml
services:
  motis:
    image: ghcr.io/motis-project/motis:latest
    ports:
      - "8080:8080"
    volumes:
      - motis-data:/data
    restart: unless-stopped

volumes:
  motis-data:
    external: true
```
