#!/usr/bin/env python3

import json
import math
import os
import random
import sys
from datetime import date, timedelta
from urllib.parse import quote

LAT, LNG = 50.7696, 6.0870
rng = random.Random(1)


def query(path, **params):
    return path + "?" + "&".join(f"{k}={quote(str(v), safe=',:;')}" for k, v in params.items())


def near(sep=","):
    return f"{LAT + rng.uniform(-0.024, 0.024):.5f}{sep}{LNG + rng.uniform(-0.06, 0.06):.5f}"


def viewport(zoom, width=1500, height=900):
    lng = 360 / 2**zoom * width / 1024
    lat = lng * height / width * math.cos(math.radians(LAT))
    return {"min": f"{LAT - lat:.5f},{LNG - lng:.5f}", "max": f"{LAT + lat:.5f},{LNG + lng:.5f}"}


def varint(x):
    out = bytearray()
    while True:
        out.append(x & 0x7F | (0x80 if x > 0x7F else 0))
        x >>= 7
        if x == 0:
            return bytes(out)


def field(number, value):
    if isinstance(value, int):
        return varint(number << 3) + varint(value & 0xFFFFFFFFFFFFFFFF)
    value = value.encode() if isinstance(value, str) else value
    return varint(number << 3 | 2) + varint(len(value)) + value


def realtime_feed(trips, day):
    feed = field(1, field(1, "2.0"))
    for trip in trips:
        delay = rng.choice((-60, 0, 60, 120, 300, 600, 1200))
        stop_time = field(1, rng.randint(1, 5)) + field(2, field(1, delay)) + field(3, field(1, delay))
        descriptor = field(1, trip.split("_", 3)[3]) + field(3, f"{day:%Y%m%d}")
        feed += field(2, field(1, trip) + field(3, field(1, descriptor) + field(2, stop_time)))
    return feed


def plan(time, n, place=near, **params):
    return [query("/api/v6/plan", fromPlace=place(), toPlace=place(), time=time, **params) for _ in range(n)]


def tile_queries():
    out = []
    for zoom in range(5, 17):
        n = 2**zoom
        x = int((LNG + 180) / 360 * n)
        y = int((1 - math.asinh(math.tan(math.radians(LAT))) / math.pi) / 2 * n)
        d = range(-3, 4) if zoom > 12 else range(1)
        out += [f"/tiles/{zoom}/{x + dx}/{y + dy}.mvt" for dx in d for dy in d]
    return out


def discovery_queries(day):
    time, end = f"{day}T08:00:00Z", f"{day}T10:00:00Z"
    return [query("/api/v6/map/stops", **viewport(10)),
            query("/api/v6/map/trips", zoom=14, **viewport(12), startTime=time, endTime=end, precision=5),
            *plan(time, 50)]


def training_queries(stops, trips, itineraries, day):
    time, end = f"{day}T08:00:00Z", f"{day}T08:03:00Z"
    ids = [s["stopId"] for s in stops]
    out = tile_queries()
    for zoom in range(6, 17):
        out.append(query("/api/v6/map/trips", zoom=zoom, **viewport(zoom), startTime=time, endTime=end, precision=5))
    for zoom in range(12, 17):
        out.append(query("/api/v6/map/stops", **viewport(zoom)))
        out.append(query("/api/experimental/map/routes", zoom=zoom, **viewport(zoom)))
    out += [query("/api/v1/map/levels", **viewport(zoom)) for zoom in range(13, 17)]
    out.append("/api/v1/map/initial")
    for n, count in ((10, 1000), (100, 250)):
        out += [query("/api/v6/stoptimes", stopId=s, time=time, n=n) for s in rng.choices(ids, k=count)]
    for s in rng.choices(stops, k=100):
        out.append(query("/api/v6/stoptimes", center=f"{s['lat']},{s['lon']}", radius=1000, time=time, n=50))
    out += [query("/api/v6/stop", stopId=s) for s in rng.choices(ids, k=250)]
    out += [query("/api/v6/trip", tripId=t) for t in rng.choices(trips, k=500)]
    for s in rng.choices(stops, k=400):
        out.append(query("/api/v1/geocode", text=s["name"][:rng.randint(2, 20)].strip()))
    out += [query("/api/v1/reverse-geocode", place=near()) for _ in range(250)]
    for t in (time, f"{day + timedelta(days=7)}T08:00:00Z"):
        out += plan(t, 100) + plan(t, 100, lambda: rng.choice(ids))
        out += plan(t, 50, arriveBy="true")
        out += plan(t, 50, pedestrianProfile="WHEELCHAIR")
        out += plan(t, 50, preTransitModes="WALK,BIKE", postTransitModes="WALK,BIKE", requireBikeTransport="true")
        out += plan(t, 50, minimizeNonTransit="true", minimizeModeSwitches="true")
        for i in range(20):
            out.append(query("/api/v6/one-to-all", one=near(), time=t, maxTravelTime=(30, 60, 90)[i % 3],
                             arriveBy="true" if i % 4 == 3 else "false"))
    out += plan(time, 50, directModes="WALK,BIKE,CAR", transitModes="")
    for mode in ("WALK", "BIKE", "CAR"):
        for _ in range(40):
            out.append(query("/api/v1/one-to-many", one=near(sep=";"), many=",".join(near(sep=";") for _ in range(60)),
                             mode=mode, max=1800, maxMatchingDistance=250, arriveBy="false"))
    out += [query("/api/v6/refresh-itinerary", itineraryId=i) for i in rng.choices(itineraries, k=200)]
    return out


def read_responses(path, day):
    with open(path) as f:
        stops, segments, *plans = [json.loads(line) for line in f]
    trips = {t["tripId"] for s in segments for t in s["trips"] if t["tripId"].startswith(f"{day:%Y%m%d}_")}
    return stops, sorted(trips), [i["id"] for p in plans for i in p["itineraries"]]


def write_queries(queries):
    with open("pgo-queries.txt", "w") as f:
        f.write("\n".join(queries) + "\n")


if __name__ == "__main__":
    day = date.fromisoformat(sys.argv[2])
    if sys.argv[1] == "discover":
        write_queries(discovery_queries(day))
    else:
        stops, trips, itineraries = read_responses("responses.txt", day)
        os.makedirs("dump_rt", exist_ok=True)
        with open("dump_rt/avv-rt", "wb") as f:
            f.write(realtime_feed(trips, day))
        write_queries(training_queries(stops, trips, itineraries, day))
