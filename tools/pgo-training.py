#!/usr/bin/env python3

import json
import math
import random
import sys
from datetime import datetime, timedelta
from urllib.parse import quote

MIN, MAX = (46.75, 7.30), (47.22, 7.80)
CITY = (46.92, 7.38), (46.98, 7.49)
FLEX = (((47.00, 7.62), (47.08, 7.74)), ((46.87, 7.47), (46.91, 7.53)))
BERN = "46.94883,7.43913"
DESTINATIONS = ("47.05864,7.62790", "46.93936,7.78740", "46.75486,7.62969", "47.37818,8.54021", "46.21022,6.14246")
rng = random.Random(1)


def query(path, **params):
    return path + "?" + "&".join(f"{k}={quote(str(v), safe=',:;')}" for k, v in params.items())


def viewport(stop, zoom, width=1500, height=900):
    lng = 360 / 2**zoom * width / 1024
    lat = lng * height / width * math.cos(math.radians(stop["lat"]))
    return {"min": f"{stop['lat'] - lat:.5f},{stop['lon'] - lng:.5f}",
            "max": f"{stop['lat'] + lat:.5f},{stop['lon'] + lng:.5f}"}


def tile(stop, zoom):
    n = 2**zoom
    x = int((stop["lon"] + 180) / 360 * n)
    y = int((1 - math.asinh(math.tan(math.radians(stop["lat"]))) / math.pi) / 2 * n)
    return f"/tiles/{zoom}/{x}/{y}.mvt"


def iso(t):
    return f"{t:%Y-%m-%dT%H:%M:%SZ}"


def discovery_queries(now):
    time, end = iso(now), iso(now + timedelta(hours=1))
    area = {"min": f"{MIN[0]},{MIN[1]}", "max": f"{MAX[0]},{MAX[1]}"}
    return [query("/api/v6/map/stops", min="45,5", max="48,11"),
            query("/api/v6/map/trips", zoom=14, **area, startTime=time, endTime=end, precision=5),
            *(query("/api/v6/plan", fromPlace=BERN, toPlace=d, time=time) for d in DESTINATIONS)]


def within(stops, lower, upper):
    return [s for s in stops if lower[0] <= s["lat"] <= upper[0] and lower[1] <= s["lon"] <= upper[1]]


def training_queries(stops, trips, itineraries, now, n):
    time, end = iso(now), iso(now + timedelta(minutes=3))
    local, city = within(stops, MIN, MAX), within(stops, *CITY)
    flex = [within(stops, *area) for area in FLEX]

    def pos(places=local, sep=","):
        stop = rng.choice(places)
        return f"{stop['lat']:.5f}{sep}{stop['lon']:.5f}"

    def stop_id(places=local):
        return rng.choice(places)["stopId"]

    def plan(t, places=local, **params):
        return query("/api/v6/plan", fromPlace=pos(places), toPlace=pos(places), time=t, **params)

    def modes(value, **params):
        return {k: value for k in ("directModes", "preTransitModes", "postTransitModes")} | params

    def rental(form_factors):
        return modes("WALK,RENTAL", **{f"{k}RentalFormFactors": form_factors
                                       for k in ("direct", "preTransit", "postTransit")})

    many = ",".join(f"{s['lat']:.5f};{s['lon']:.5f}" for s in stops)
    out = []
    for i in range(n):
        s, zoom = rng.choice(local), (6, 9, 12, 14, 16)[i % 5]
        out += [
            "/api/v1/map/initial",
            tile(s, zoom),
            query("/api/v6/map/trips", zoom=zoom, **viewport(s, zoom), startTime=time, endTime=end, precision=5),
            query("/api/experimental/map/routes", zoom=zoom, **viewport(s, zoom)),
            query("/api/v6/map/stops", **viewport(s, 12 + i % 5)),
            query("/api/v1/map/rentals", **viewport(rng.choice(city), 12 + i % 5)),
            query("/api/v1/map/levels", **viewport(s, 15)),
            query("/api/v6/stoptimes", stopId=stop_id(), time=time, n=10),
            query("/api/v6/stoptimes", stopId=stop_id(), time=time, n=100),
            query("/api/v6/stoptimes", center=pos(), radius=1000, time=time, n=50),
            query("/api/v6/stop", stopId=stop_id()),
            query("/api/v6/trip", tripId=rng.choice(trips)),
            query("/api/v6/refresh-itinerary", itineraryId=rng.choice(itineraries)),
            query("/api/v1/geocode", text=s["name"][:rng.randint(2, 20)].strip()),
            query("/api/v1/reverse-geocode", place=pos()),
            plan(time, directModes="WALK,BIKE,CAR", transitModes=""),
            *(query("/api/v1/one-to-many", one=pos(sep=";"), many=many, mode=mode, max=7200,
                    maxMatchingDistance=250, arriveBy="false") for mode in ("WALK", "BIKE", "CAR")),
        ]
        for t in (time, iso(now + timedelta(days=7))):
            out += [
                plan(t),
                plan(t, stops),
                query("/api/v6/plan", fromPlace=stop_id(stops), toPlace=stop_id(stops), time=t),
                plan(t, stops, arriveBy="true"),
                plan(t, pedestrianProfile="WHEELCHAIR"),
                plan(t, preTransitModes="WALK,BIKE", postTransitModes="WALK,BIKE", requireBikeTransport="true"),
                plan(t, minimizeNonTransit="true", minimizeModeSwitches="true"),
                plan(t, city, **rental("BICYCLE,CARGO_BICYCLE,SCOOTER_STANDING")),
                plan(t, city, **rental("CAR")),
                plan(t, flex[i % 2], **modes("WALK,FLEX")),
                query("/api/v6/one-to-all", one=pos(), time=t, maxTravelTime=(30, 60, 90)[i % 3],
                      arriveBy=("false", "true")[i % 2]),
            ]
    return out


def read_responses(path):
    with open(path) as f:
        stops, segments, *plans = [json.loads(line) for line in f]
    trips = {t["tripId"] for s in segments for t in s["trips"]}
    return stops, sorted(trips), [i["id"] for p in plans for i in p["itineraries"]]


def write_queries(queries):
    with open("pgo-queries.txt", "w") as f:
        f.write("\n".join(queries) + "\n")


if __name__ == "__main__":
    now = datetime.fromisoformat(sys.argv[2])
    if sys.argv[1] == "discover":
        write_queries(discovery_queries(now))
    else:
        write_queries(training_queries(*read_responses("responses.txt"), now, 5))
