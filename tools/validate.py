#!/usr/bin/env python3

import argparse
import array
import atexit
import datetime
import itertools
import json
import mmap
import os
import random
import re
import shlex
import shutil
import signal
import subprocess
import sys
import time

from transfer_rules import Checker, format_violation

ALL_MODES = ["AIRPLANE", "HIGHSPEED_RAIL", "LONG_DISTANCE", "COACH",
             "NIGHT_RAIL", "RIDE_SHARING", "REGIONAL_RAIL", "SUBURBAN",
             "SUBWAY", "TRAM", "BUS", "FERRY", "ODM", "FUNICULAR",
             "AERIAL_LIFT", "OTHER"]

# Sanitizer reports use the same non-zero exit codes as a normal failure, so
# they are recognized by their output.
SANITIZER_MARKERS = ("AddressSanitizer", "UndefinedBehaviorSanitizer",
                     "LeakSanitizer", "ThreadSanitizer", "runtime error:",
                     "COMPUTE-SANITIZER")

# Routing errors the server recovers from silently (PONG falls back to RAPTOR,
# BMRAPP to PONG, the GPU to the CPU, a journey whose reconstruction or
# realization fails is dropped). The comparison can still pass, so the batch
# output is checked for them.
ROUTING_ERROR_MARKERS = ("PONG EXCEPTION", "BMRAPP EXCEPTION", "GPU EXCEPTION",
                         "reconstruct failed")

# BM-RAPTOR cases (label suffix, query): arrival only, + walking, every
# criterion, and a fixed time (on-trip)
BMRAP_VARIANTS = (("", ""), ("-walk", "&minimizeNonTransit=true"),
                  ("-all", "&minimizeNonTransit=true&minimizeModeSwitches=true"
                           "&minimizeWithout=BUS"),
                  ("-ontrip", "&minimizeNonTransit=true&timetableView=false"))

def run(cmd, cwd=None):
    # Both streams are kept and echoed on failure: for a sanitizer build the
    # report is the whole point, and discarding it would leave only an exit
    # code. ASan and UBSan write to stderr, compute-sanitizer to stdout.
    p = subprocess.run(cmd, cwd=cwd, stdout=subprocess.PIPE,
                       stderr=subprocess.PIPE)
    if p.returncode != 0:
        for stream in (p.stdout, p.stderr):
            sys.stderr.write(stream.decode("utf-8", "replace"))
        sys.exit("validate: '%s' failed with exit code %d"
                 % (" ".join(cmd), p.returncode))
    return (p.stdout + p.stderr).decode("utf-8", "replace")


def generate(motis, data, n, date, work, modes=None, bounds=None):
    cmd = [motis, "generate", "-d", data, "-n", str(n), "--lb_rank", "0",
           "--first_day", date, "--n_days", "1"]
    if modes:
        cmd += ["-m", modes]
    if bounds:
        cmd += ["-b", bounds]
    run(cmd, cwd=work)  # deterministic: seeded counter + fixed date
    with open(os.path.join(work, "queries.txt")) as f:
        lines = [ln.rstrip("\n") for ln in f if ln.strip()]
    if not lines:
        sys.exit("validate: 'generate' produced no queries (data=%s, modes=%s)" % (data, modes))
    return lines


def batch(motis, data, qfile, out, rt_dir, gbfs_dir=None, n_threads=None,
          launcher=None):
    cmd = list(launcher or []) + [motis, "batch", "-d", data, "-q", qfile,
                                  "-r", out]
    if n_threads:
        cmd += ["--n_threads", str(n_threads)]
    if rt_dir:
        cmd.append("--rt")  # applies dump_rt/ from cwd
    t0 = time.perf_counter()
    # Both dump_rt/ and dump_gbfs/ are resolved relative to the working
    # directory, so a run needing both wants them side by side in one dir.
    output = run(cmd, cwd=gbfs_dir or rt_dir)
    return time.perf_counter() - t0, output  # wall time (whole batch)


def routing_errors(output):
    return [ln for ln in output.splitlines()
            if any(m in ln for m in ROUTING_ERROR_MARKERS)]


def random_outages(fasta_in, date, seed, out):
    # Random maintenance windows for half of the working elevators: on the
    # query day mostly short, some for hours, a few for longer than
    # footpath::kMax (4:14h). Many last for weeks and start up to 60
    # days before or after the query day: broken and working periods both
    # exceed routing::kMaxTravelTime and the 16 bit duration_t.
    rng = random.Random(seed)
    with open(fasta_in) as f:
        elevators = json.load(f)
    day = datetime.datetime.strptime(date, "%Y-%m-%d")
    fmt = "%Y-%m-%dT%H:%M:%S"
    n_elevators = n_windows = 0
    for e in elevators:
        if (e.get("type") != "ELEVATOR" or e.get("state") != "ACTIVE" or
                "geocoordX" not in e or rng.random() >= 0.5):
            continue
        windows = []
        for _ in range(rng.randint(1, 3)):
            r = rng.random()
            if r < 0.80:
                minutes = (rng.randint(10, 120) if r < 0.50 else
                           rng.randint(120, 360) if r < 0.75 else
                           rng.randint(540, 720))
                start = day + datetime.timedelta(
                    minutes=rng.randint(3 * 60, 21 * 60))
            else:
                minutes = rng.randint(30, 60) * 24 * 60
                start = day + datetime.timedelta(
                    days=rng.randint(-60, 60), minutes=rng.randint(0, 24 * 60))
            windows.append([start, start + datetime.timedelta(minutes=minutes)])
        windows.sort()
        merged = []
        for start, end in windows:
            if merged and start <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], end)
            else:
                merged.append([start, end])
        # With windows, motis ignores the state: working outside the windows.
        e["outOfService"] = [[s.strftime(fmt), t.strftime(fmt)]
                             for s, t in merged]
        n_elevators += 1
        n_windows += len(merged)
    with open(out, "w") as f:
        json.dump(elevators, f)
    print("elevators: %d outages on %d elevators (seed %d)"
          % (n_windows, n_elevators, seed))


def elevator_data(data, fasta, work):
    # Same data, but with the elevators initialized from `fasta` (td footpaths
    # for the wheelchair profile). Only config.yml differs, the rest is linked.
    overlay = os.path.join(work, "data-elevators")
    os.makedirs(overlay)
    for entry in os.listdir(data):
        if entry != "config.yml":
            os.symlink(os.path.join(data, entry), os.path.join(overlay, entry))
    with open(os.path.join(data, "config.yml")) as f:
        config = f.read()
    config = re.sub(r"^elevators:.*\n(?:[ \t]+.*\n)*", "", config, flags=re.M)
    config += "elevators:\n  init: %s\n" % json.dumps(fasta)
    with open(os.path.join(overlay, "config.yml"), "w") as f:
        f.write(config)
    return overlay


def pct(vals, p):
    s = sorted(vals)
    return s[min(len(s) - 1, int(p * len(s)))]


def gpu_fallbacks(lines):
    n = 0
    for ln in lines:
        if '"gpu_used"' not in ln:
            continue
        try:
            v = json.loads(ln).get("debugOutput", {}).get("gpu_used")
        except (ValueError, AttributeError):
            continue
        if v is not None and not v:
            n += 1
    return n


def invalid_durations(lines):
    # legs with a missing or negative duration: a leg must carry a duration in
    # seconds (required in the API schema) and it must not end before it starts
    out = []
    for idx, ln in enumerate(lines):
        try:
            r = json.loads(ln)
        except ValueError:
            continue
        for itin in (r.get("itineraries") or []) + (r.get("direct") or []):
            for leg in itin.get("legs") or []:
                d = leg.get("duration")
                if d is None or d < 0:
                    out.append((idx, leg.get("mode", "?"), d))
    return out


def dummy_legs(lines, routed_q=()):
    out = []
    for idx, ln in enumerate(lines):
        if '"cancelled":true' not in ln.replace(" ", ""):
            continue
        try:
            r = json.loads(ln)
        except ValueError:
            continue
        routed = idx < len(routed_q) and routed_q[idx]
        for itin in (r.get("itineraries") or []) + (r.get("direct") or []):
            for leg in itin.get("legs") or []:
                if not leg.get("cancelled") or "tripId" in leg:
                    continue
                # A transfer runs stop to stop; a first/last mile leg has the
                # query endpoint (vertexType != TRANSIT) on one side.
                transfer = all((leg.get(end) or {}).get("vertexType") ==
                               "TRANSIT" for end in ("from", "to"))
                if routed or not transfer:
                    out.append((idx, leg.get("mode", "?")))
    return out


def iso_unix(t):
    return datetime.datetime.fromisoformat(t.replace("Z", "+00:00")).timestamp()


def searched(r):
    # the searched window (departures; arriveBy: arrivals) from the page
    # cursors, None without them (a fixed time cannot be paged)
    e, l = r.get("previousPageCursor") or "", r.get("nextPageCursor") or ""
    if not e.startswith("EARLIER|") or not l.startswith("LATER|"):
        return None
    return int(e.split("|")[1]), int(l.split("|")[1])


def missing_in(a_line, b_line, arrive_by, criteria):
    # the itineraries of a inside both searched windows that b lacks
    try:
        a, b = json.loads(a_line), json.loads(b_line)
    except ValueError:
        return []
    wa, wb = searched(a), searched(b)
    if wa is None or wb is None:
        return []
    lo, hi = max(wa[0], wb[0]), min(wa[1], wb[1])
    key = lambda it: (it["startTime"], it["endTime"], it["transfers"],
                      json.dumps(it.get("criteria") or {}, sort_keys=True)
                      if criteria else "")
    have = {key(it) for it in b.get("itineraries") or []}
    return [key(it) for it in a.get("itineraries") or []
            if lo <= iso_unix(it["endTime" if arrive_by else "startTime"]) < hi
            and key(it) not in have]


def page_cursors(line, arrive_by):
    # (verdict suffix, page cursor) of the two pages overlapping this one, both
    # through motis' paging: the paging direction from the first journey on
    # (arriveBy: up to the last arrival), and the opposite one up to the last
    # journey (arriveBy: from the first arrival on)
    try:
        its = json.loads(line).get("itineraries") or []
    except ValueError:
        return []
    if not its:
        return []
    ts = [int(iso_unix(it["endTime" if arrive_by else "startTime"]))
          for it in its]
    later, earlier = "LATER%%7C%d" % min(ts), "EARLIER%%7C%d" % (max(ts) + 60)
    if arrive_by:
        later, earlier = earlier, later
    return [("-paging", later), ("-paging-opposed", earlier)]


def exec_times(lines):
    # per-query routing time (ms) from debugOutput.execute_time
    out = []
    for ln in lines:
        if '"execute_time"' not in ln:
            continue
        try:
            v = json.loads(ln).get("debugOutput", {}).get("execute_time")
        except (ValueError, AttributeError):
            continue
        if v is not None:
            out.append(float(v))
    return out


def bin_labels(bins):
    # parent dir name (build/cpu -> "cpu", build/cuda -> "cuda"); unique-ified
    labels, seen = [], {}
    for i, b in enumerate(bins):
        lbl = os.path.basename(os.path.dirname(b)) or ("bin%d" % i)
        if lbl in seen:
            lbl = "%s#%d" % (lbl, i)
        seen[lbl] = True
        labels.append(lbl)
    return labels


class Lines:
    # The lines of a response file, decoded on access (slices are views): the
    # responses of a big batch (Germany at n=1000 plus its pages) do not fit
    # into memory as strings.
    def __init__(self, path, lo=0, hi=None, data=None, starts=None):
        if data is None:
            with open(path, "rb") as f:
                size = os.fstat(f.fileno()).st_size
                data = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) \
                    if size else b""
            starts = array.array("Q", [0])
            pos = data.find(b"\n")
            while pos != -1:
                starts.append(pos + 1)
                pos = data.find(b"\n", pos + 1)
            # each line ends one before the next start: after a trailing
            # newline that start is the end of the data, else one past it
            if data and starts[-1] != len(data):
                starts.append(len(data) + 1)
        self._data, self._starts = data, starts
        self._lo = lo
        self._hi = len(starts) - 1 if hi is None else hi

    def __len__(self):
        return self._hi - self._lo

    def __getitem__(self, i):
        if isinstance(i, slice):
            lo, hi, step = i.indices(len(self))
            assert step == 1
            return Lines(None, self._lo + lo, self._lo + max(lo, hi),
                         self._data, self._starts)
        if i < 0:
            i += len(self)
        if not 0 <= i < len(self):
            raise IndexError(i)
        j = self._lo + i
        return self._data[self._starts[j]:self._starts[j + 1] - 1] \
            .decode("utf-8")

    def __iter__(self):
        return (self[i] for i in range(len(self)))


def compare(motis, qlines, responses, work, label):
    # Write queries.
    qf = os.path.join(work, label + ".q")
    with open(qf, "w") as f:
        f.write("\n".join(qlines) + "\n")

    # Write responses.
    files = []
    for i, resp in enumerate(responses):
        rf = "%s.%d.json" % (qf, i)
        with open(rf, "w") as f:
            for ln in resp:
                f.write(ln + "\n")
        files.append(rf)

    # Run compare for reference vs all.
    ok = True
    for f in files[1:]:
        p = subprocess.run([motis, "compare", "-q", qf, "-r", files[0], f],
                           stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        err = p.stderr.decode("utf-8", "replace")
        # 'compare' reports differing results with a non-zero exit code, and so
        # does a sanitizer that fires inside it. Tell the two apart, otherwise a
        # crash is reported as "results differ" and its report is lost.
        if p.returncode < 0 or any(m in err for m in SANITIZER_MARKERS):
            sys.stderr.write(err)
            sys.exit("validate: 'motis compare' died with exit code %d instead "
                     "of comparing (see the report above)" % p.returncode)
        ok = ok and p.returncode == 0
    return ok


def suffix(case):
    s = ("&joinInterlinedLegs=false&maxDirectTime=0&algorithm="
         + case["algorithm"])
    if case["arrive_by"]:
        s += "&arriveBy=true"
    if case["clasz"]:
        s += "&transitModes=" + case["clasz"]
    if case["routed"]:
        s += "&useRoutedTransfers=true"  # prf_idx 1 = osr-routed foot footpaths
    if case["wheelchair"]:
        # prf_idx 2 + stop accessibility + td footpaths (elevator status)
        s += "&useRoutedTransfers=true&pedestrianProfile=WHEELCHAIR"
    if case["bike"]:
        s += "&requireBikeTransport=true"  # bike carriage on all transit legs
    if case["car"]:
        s += "&requireCarTransport=true"  # car carriage on all transit legs
    if case["rental"]:
        # GBFS first/last mile (bike_sharing profile). Needs a gbfs section in
        # the config; with canned_gbfs the feeds come from dump_gbfs/.
        s += ("&preTransitModes=WALK,RENTAL&postTransitModes=WALK,RENTAL"
              "&preTransitRentalFormFactors=BICYCLE,SCOOTER_STANDING"
              "&postTransitRentalFormFactors=BICYCLE,SCOOTER_STANDING"
              # direct rental is a separate code path from the pre/post offsets
              "&directModes=WALK,RENTAL"
              "&directRentalFormFactors=BICYCLE,SCOOTER_STANDING")
    if case["tts"]:
        # non-default transfer time settings: additional + max(min, dur*factor)
        s += "&minTransferTime=10&transferTimeFactor=1.5&additionalTransferTime=3"
    return s + case["extra"]


def build_cases(bases, restricted, rt, routed, wheelchair, bike, car, tts):
    cases = []

    # With a --rt-dir, every case runs on the realtime timetable: it holds the
    # same trips as the static one plus the updates, so a second non-rt pass
    # would just re-run the same queries against a subset of the data. The
    # Rt=false raptor instantiation stays covered by the runs without --rt-dir.
    sfx = "-rt" if rt else ""

    def add(label, base, algorithm="PONG", arrive_by=False, clasz=None,
            routed=False, wheelchair=False, bike=False, car=False,
            tts=False, rental=False, extra="", peer=None):
        cases.append(dict(label=label + sfx, base=base, algorithm=algorithm,
                          arrive_by=arrive_by, clasz=clasz, rt=rt,
                          routed=routed, wheelchair=wheelchair, bike=bike,
                          car=car, tts=tts, rental=rental, extra=extra,
                          peer=peer + sfx if peer else None))

    # BMRAPP next to its PONG peer (`label` with -pong-), which it must contain
    def add_bmrap(label, base, variants=BMRAP_VARIANTS, **kw):
        for d, arrive_by in (("fwd", False), ("bwd", True)):
            for v, extra in variants:
                add(label % ("bmrapp", d) + v, base, algorithm="BMRAPP",
                    arrive_by=arrive_by, extra=extra,
                    peer=label % ("pong", d), **kw)

    for qt in bases:
        if qt == "flex":
            for algo in ("PONG", "RAPTOR"):
                add("flex-%s-fwd" % algo.lower(), qt, algorithm=algo)
                add("flex-%s-bwd" % algo.lower(), qt, algorithm=algo,
                    arrive_by=True)
            add_bmrap("flex-%s-%s", qt, variants=BMRAP_VARIANTS[1:2])
            continue
        if qt == "rental":
            for algo in ("PONG", "RAPTOR"):
                add("rental-%s-fwd" % algo.lower(), qt, algorithm=algo,
                    rental=True)
                add("rental-%s-bwd" % algo.lower(), qt, algorithm=algo,
                    arrive_by=True, rental=True)
            add_bmrap("rental-%s-%s", qt, variants=BMRAP_VARIANTS[1:2],
                      rental=True)
            continue
        for algo in ("PONG", "RAPTOR"):
            add("%s-%s-fwd" % (qt, algo.lower()), qt, algorithm=algo)
            add("%s-%s-bwd" % (qt, algo.lower()), qt, algorithm=algo, arrive_by=True)
        add_bmrap(qt + "-%s-%s", qt)
        if restricted:
            add("%s-pong-fwd-clasz" % qt, qt, clasz=restricted)
            add("%s-pong-bwd-clasz" % qt, qt, arrive_by=True, clasz=restricted)
        if routed:
            add("%s-pong-fwd-routed" % qt, qt, routed=True)
            add("%s-pong-bwd-routed" % qt, qt, arrive_by=True, routed=True)
            add("%s-raptor-fwd-routed" % qt, qt, algorithm="RAPTOR", routed=True)
        if wheelchair:
            add("%s-pong-fwd-wheelchair" % qt, qt, wheelchair=True)
            add("%s-pong-bwd-wheelchair" % qt, qt, arrive_by=True, wheelchair=True)
            add_bmrap(qt + "-%s-%s-wheelchair", qt,
                      variants=BMRAP_VARIANTS[:2], wheelchair=True)
        if bike:
            add("%s-pong-fwd-bike" % qt, qt, bike=True)
            add("%s-pong-bwd-bike" % qt, qt, arrive_by=True, bike=True)
            add("%s-raptor-fwd-bike" % qt, qt, algorithm="RAPTOR", bike=True)
        if car:
            add("%s-pong-fwd-car" % qt, qt, car=True)
            add("%s-pong-bwd-car" % qt, qt, arrive_by=True, car=True)
        if tts:
            add("%s-pong-fwd-tts" % qt, qt, tts=True)
            add("%s-pong-bwd-tts" % qt, qt, arrive_by=True, tts=True)
            add("%s-raptor-fwd-tts" % qt, qt, algorithm="RAPTOR", tts=True)
    return cases


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("binaries", nargs="+", help="motis binaries to compare (first = reference)")
    ap.add_argument("--data", required=True, help="imported data dir (tt + osr)")
    ap.add_argument("--name", default="dataset")
    ap.add_argument("--rt-dir", help="dir containing dump_rt/ (enables --rt cases)")
    ap.add_argument("--bounds",
                    help="restrict generated query endpoints to a GeoJSON area "
                         "(passed to 'motis generate -b'); \"europe\" is a "
                         "built-in shorthand")
    ap.add_argument("--gbfs-dir",
                    help="dir containing dump_gbfs/ (required by --rental; the "
                         "data config must set gbfs.canned_gbfs)")
    ap.add_argument("--station", action="store_true",
                    help="test stop-id queries (with street routing these fall "
                         "back to the stop coordinate + equivalences, so "
                         "--intermodal usually covers them)")
    ap.add_argument("--intermodal", action="store_true",
                    help="test -m WALK queries (coordinate endpoints + street "
                         "routing offsets)")
    ap.add_argument("--routed-footpaths", action="store_true",
                    help="also test useRoutedTransfers=true (osr-routed foot profile); "
                         "requires osr_footpath: true in the imported data")
    ap.add_argument("--wheelchair", action="store_true",
                    help="also test pedestrianProfile=WHEELCHAIR (prf_idx 2, stop "
                         "accessibility, td footpaths); requires osr_footpath: true")
    ap.add_argument("--flex", action="store_true",
                    help="test -m WALK,FLEX queries seeded inside flex areas "
                         "(td_start_/td_dest_ offsets); requires flex feeds + osr")
    ap.add_argument("--bike", action="store_true",
                    help="also test requireBikeTransport=true (bike carriage "
                         "route/section filters)")
    ap.add_argument("--car", action="store_true",
                    help="also test requireCarTransport=true (car carriage "
                         "route/section filters)")
    ap.add_argument("--rental", action="store_true",
                    help="own query base testing RENTAL pre/post transit and "
                         "direct (GBFS bike_sharing); no plain intermodal cases "
                         "are added. Requires a gbfs section in the data config, "
                         "e.g. canned_gbfs with a dump_gbfs/ next to the working "
                         "directory")
    ap.add_argument("--tts", action="store_true",
                    help="also test non-default transfer time settings "
                         "(minTransferTime/transferTimeFactor/additionalTransferTime)")
    ap.add_argument("--exclude-transit-modes",
                    help="API transit modes dropped for the clasz-filter cases, "
                         "comma-separated (e.g. COACH or HIGHSPEED_RAIL,COACH)")
    ap.add_argument("--only",
                    help="only run cases whose label contains one of these "
                         "comma-separated strings. Labels are "
                         "<type>-<algorithm>-<direction>[-<variant>][-rt] "
                         "with type station, intermodal, flex or rental, "
                         "algorithm pong, raptor or bmrapp and direction fwd "
                         "or bwd. bmrapp adds -walk, -all and -ontrip "
                         "(minimize criteria, a fixed time). "
                         "Only station and intermodal have variants: clasz, "
                         "wheelchair and car with pong, routed, bike and tts "
                         "with pong and raptor-fwd.")
    ap.add_argument("--elevators",
                    help="FaSta elevator snapshot: adds random maintenance "
                         "windows on --date and routes with these elevators "
                         "(td footpaths for --wheelchair)")
    ap.add_argument("--elevator-seed", type=int, default=42,
                    help="seed for the random maintenance windows")
    ap.add_argument("--launcher",
                    help="command prefixing 'motis batch' (e.g. "
                         "'compute-sanitizer --tool memcheck --error-exitcode 1')")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--n_threads", type=int,
                    help="'motis batch' worker threads (default: hardware "
                         "concurrency); lower it if the batch runs out of RAM")
    ap.add_argument("--feed-dir",
                    help="where the dataset paths of the data dir's config.yml "
                         "are rooted, for the transfer rule check (default: "
                         "the parent of --data, where the import ran)")
    ap.add_argument("--date", required=True,
                    help="pinned query day; pick the heaviest day class (e.g. "
                         "a Friday) and capture the rt dump on that same day")
    a = ap.parse_args()

    bins = [os.path.abspath(b) for b in a.binaries]
    launcher = shlex.split(a.launcher) if a.launcher else None
    data = os.path.abspath(a.data)
    rt_dir = os.path.abspath(a.rt_dir) if a.rt_dir else None
    gbfs_dir = os.path.abspath(a.gbfs_dir) if a.gbfs_dir else None
    if a.rental and gbfs_dir is None:
        sys.exit("validate: --rental needs --gbfs-dir (dir containing dump_gbfs/)")

    # Journeys on the default profile have to obey the feeds' transfer rules.
    config = os.path.join(data, "config.yml")
    checker = Checker.from_config(
        config, os.path.abspath(a.feed_dir) if a.feed_dir
        else os.path.dirname(data)) if os.path.exists(config) else None

    # One folder per PID -> don't interfere with parallel runs.
    work = os.path.abspath("validate-%d" % os.getpid())
    shutil.rmtree(work, True)
    os.makedirs(work)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    atexit.register(shutil.rmtree, work, True)

    excluded = set(a.exclude_transit_modes.split(",")) if a.exclude_transit_modes else set()
    restricted = ",".join(m for m in ALL_MODES if m not in excluded) if excluded else None

    # Make progress is visible live.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)

    print("== %s ==" % a.name)

    if a.elevators:
        fasta = os.path.join(work, "fasta.json")
        random_outages(os.path.abspath(a.elevators), a.date, a.elevator_seed,
                       fasta)
        data = elevator_data(data, fasta, work)

    labels = bin_labels(bins)

    bases = {}
    if a.station:
        print("generating station queries (n=%d)..." % a.n)
        bases["station"] = generate(bins[0], data, a.n, a.date, work,
                                    bounds=a.bounds)
    if a.intermodal:
        print("generating intermodal queries (n=%d)..." % a.n)
        bases["intermodal"] = generate(bins[0], data, a.n, a.date, work,
                                       modes="WALK", bounds=a.bounds)
    if a.flex:
        print("generating flex queries (n=%d)..." % a.n)
        bases["flex"] = generate(bins[0], data, a.n, a.date, work,
                                       modes="WALK,FLEX", bounds=a.bounds)
    if a.rental:
        print("generating rental queries (n=%d)..." % a.n)
        bases["rental"] = generate(bins[0], data, a.n, a.date, work,
                                   modes="WALK", bounds=a.bounds)
    if not bases:
        sys.exit("validate: no query bases selected (specify at least one of "
                 "--station / --intermodal / --flex / --rental)")
    cases = build_cases(bases, restricted, rt_dir is not None, a.routed_footpaths,
                        a.wheelchair, a.bike, a.car, a.tts)
    if a.only:
        only = a.only.split(",")
        cases = [c for c in cases if any(o in c["label"] for o in only)]

    results = []
    lat = []  # (case_label, per-binary [execute_time ms] lists)
    wall = [0.0] * len(bins)  # total batch wall time per binary
    n_queries = 0  # total queries run per binary (same file for all)
    fails = 0
    for rt, rental in ((False, False), (False, True), (True, False),
                       (True, True)):
        # FILTER CASES
        group = [c for c in cases
                 if c["rt"] == rt and c["rental"] == rental]
        if not group:
            continue

        # WRITE QUERIES BATCH
        combined = os.path.join(work, "rt%d_rental%d.q" % (rt, rental))
        spans, offsets = [], 0
        routed_q = []  # per query: does its case street route transfers?
        with open(combined, "w") as out:
            for c in group:
                qlines = [q + suffix(c) for q in bases[c["base"]]]
                out.write("\n".join(qlines) + "\n")
                spans.append((c["label"], qlines, offsets, len(qlines)))
                offsets += len(qlines)
                routed_q += [c["routed"] or c["wheelchair"]] * len(qlines)
        n_queries += offsets

        # RUN BATCH (the long pole: each cold-loads tt+osr, then routes)
        outs = []
        for i, b in enumerate(bins):
            o = "%s.%d" % (combined, i)
            print("[rt=%d rental=%d] batching %d queries on %s..." %
                  (rt, rental, offsets, labels[i]))
            t, output = batch(b, data, combined, o, rt_dir if rt else None,
                              gbfs_dir if rental else None, a.n_threads,
                              launcher)
            wall[i] += t
            print("[rt=%d rental=%d]   %s done in %.0fs" %
                  (rt, rental, labels[i], wall[i]))
            outs.append(Lines(o))

            # Check GPU -> CPU fallbacks
            # CUDA code throws error, e.g. cudaMalloc failed
            # -> exception
            # -> CPU takes over (gpu_used: 0)
            n_cpu = gpu_fallbacks(outs[-1])
            if n_cpu:
                sys.exit("validate: %s routed %d queries on the CPU although it "
                         "is a CUDA build. With a sanitizer build this usually "
                         "means ASAN_OPTIONS is missing protect_shadow_gap=0."
                         % (labels[i], n_cpu))

            errors = routing_errors(output)
            if errors:
                sys.exit("validate: %s reported %d routing error(s), first: %s"
                         % (labels[i], len(errors), errors[0]))

            neg = invalid_durations(outs[-1])
            if neg:
                modes = sorted({m for _, m, _ in neg})
                sys.exit("validate: %s returned %d leg(s) with a missing or "
                         "negative duration (modes: %s). "
                         "First failing response: query %d."
                         % (labels[i], len(neg), ", ".join(modes),
                            neg[0][0] + 1))

            # FIXME: re-enable
            #
            # dummies = dummy_legs(outs[-1], routed_q)
            # if dummies:
            #     modes = sorted({m for _, m in dummies})
            #     sys.exit("validate: %s returned %d dummy leg(s) (modes: %s) - "
            #              "street routing found no path for an access or "
            #              "egress leg (or a routed transfer). First failing "
            #              "response: query %d."
            #              % (labels[i], len(dummies), ", ".join(modes),
            #                 dummies[0][0] + 1))

        # TRANSFER RULES: one pass over the responses of all binaries, so every
        # feed is read once per group. The routed, wheelchair and tts cases
        # route on profiles that ignore transfers.txt.
        rule_violations = {}  # (binary, case label) -> violations
        if checker is not None:
            views, owner = [], []
            for i, o in enumerate(outs):
                for c, (label, _, start, count) in zip(group, spans):
                    if c["routed"] or c["wheelchair"] or c["tts"]:
                        continue
                    views.append(o[start:start + count])
                    owner += [(i, label, q) for q in range(count)]
            summary, violations = checker.check(
                itertools.chain.from_iterable(views))
            print("[rt=%d rental=%d] transfer rules: %s, %d violation(s)"
                  % (rt, rental, summary, len(violations)))
            for v in violations:
                i, label, q = owner[v[0]]
                rule_violations.setdefault((i, label), []).append(
                    (q,) + tuple(v[1:]))

        # COMPARE REF VS ALL (print each verdict as it completes)
        case_of = {c["label"]: c for c in group}
        span_of = {label: start for label, _, start, _ in spans}
        for label, qlines, start, count in spans:
            responses = [o[start:start + count] for o in outs]
            # BMRAPP keeps every PONG journey (its anchors) of both windows
            c, lacks = case_of[label], None
            if c["peer"] in span_of and "timetableView=false" not in c["extra"]:
                peer = span_of[c["peer"]]
                lacks = next(((i, q, m) for i, o in enumerate(outs)
                              for q in range(count)
                              for m in [missing_in(o[peer + q], o[start + q],
                                                   c["arrive_by"], False)]
                              if m), None)
            lat.append((label, [exec_times(r) for r in responses]))
            gpu = max(sum(1 for ln in r if '"gpu_used":1' in ln) for r in responses)
            fell_back = next(((i, sum(1 for ln in r if '"gpu_used":0' in ln))
                              for i, r in enumerate(responses)
                              if any('"gpu_used":0' in ln for ln in r)), None)
            violated = next(((i, rule_violations[(i, label)])
                             for i in range(len(bins))
                             if (i, label) in rule_violations), None)
            if not compare(bins[0], qlines, responses, work, label):
                ok, detail = False, "mismatch (motis compare)"
            elif lacks is not None:
                i, q, m = lacks
                ok, detail = False, ("%s: lacks %d PONG journey(s) of query %d, "
                                     "first: %s" % (labels[i], len(m), q, m[0]))
            elif violated is not None:
                i, vs = violated
                ok, detail = False, ("%s: %d transfer rule violation(s), first: %s"
                                     % (labels[i], len(vs),
                                        format_violation(vs[0])))
            elif fell_back is not None:
                ok, detail = False, ("bin%d fell back to CPU on %d/%d queries"
                                     % (fell_back[0], fell_back[1], count))
            else:
                ok, detail = True, "%d ok, gpu_used=%d" % (count, gpu)
            results.append((label, ok, detail))
            fails += 0 if ok else 1
            print("%s %-34s %s" % ("PASS" if ok else "FAIL", label, detail))

        # PAGING: the page from the first journey on (arriveBy: up to the last
        # arrival) overlaps this one; both must agree inside both windows
        page = []  # (verdict label, case label, response line, query)
        for c, (label, qlines, start, count) in zip(group, spans):
            if (c["algorithm"] in ("PONG", "BMRAPP")
                    and "timetableView=false" not in c["extra"]):
                for q in range(count):
                    for kind, cursor in page_cursors(outs[0][start + q],
                                                     c["arrive_by"]):
                        page.append((label + kind, label, start + q,
                                     qlines[q] + "&pageCursor=" + cursor))
        if page:
            pf = os.path.join(work, "rt%d_rental%d.page.q" % (rt, rental))
            with open(pf, "w") as f:
                f.write("\n".join(q for _, _, _, q in page) + "\n")
            n_queries += len(page)
            differ = {}  # label -> (binary, response line, first difference)
            for i, b in enumerate(bins):
                o = "%s.%d" % (pf, i)
                print("[rt=%d rental=%d] paging %d queries on %s..." %
                      (rt, rental, len(page), labels[i]))
                t, output = batch(b, data, pf, o, rt_dir if rt else None,
                                  gbfs_dir if rental else None, a.n_threads,
                                  launcher)
                wall[i] += t
                errors = routing_errors(output)
                if errors:
                    sys.exit("validate: %s reported %d routing error(s) while "
                             "paging, first: %s" % (labels[i], len(errors),
                                                    errors[0]))
                again = Lines(o)
                for (verdict, label, line, pq), r2 in zip(page, again):
                    r1, arrive_by = outs[i][line], case_of[label]["arrive_by"]
                    lost = missing_in(r1, r2, arrive_by, True)
                    new = missing_in(r2, r1, arrive_by, True)
                    if (lost or new) and verdict not in differ:
                        side = (("the page lacks", lost[0]) if lost else
                                ("the response lacks", new[0]))
                        differ[verdict] = (i, line) + side
                        # both responses and the page query, for a rerun
                        dump = "%s.paging-diff.json" % verdict
                        windows = [searched(json.loads(x)) for x in (r1, r2)]
                        with open(dump, "w") as df:
                            json.dump({"query": pq.rsplit("&pageCursor=", 1)[0],
                                       "page_query": pq,
                                       "windows": windows,
                                       "response": json.loads(r1),
                                       "page": json.loads(r2)}, df)
            for verdict in dict.fromkeys(v for v, _, _, _ in page):
                ok = verdict not in differ
                detail = ("consistent" if ok else
                          "%s: response %d, %s %s (windows and responses: "
                          "%s.paging-diff.json)"
                          % ((labels[differ[verdict][0]],) +
                             differ[verdict][1:] + (verdict,)))
                results.append((verdict, ok, detail))
                fails += 0 if ok else 1
                print("%s %-34s %s" % ("PASS" if ok else "FAIL", verdict,
                                       detail))

    if not results:
        sys.exit("validate: no cases ran -- nothing validated")

    print("%s: %d passed, %d failed" % (a.name, len(results) - fails, fails))

    print_tables(a.name, labels, lat, wall, n_queries)

    sys.exit(1 if fails else 0)


def emit_table(headers, rows, right):
    # aligned (padded) markdown: readable as plain text in a CI log AND valid
    # markdown. `right` = set of column indices to right-align (numbers).
    w = [len(h) for h in headers]
    for r in rows:
        for i, c in enumerate(r):
            w[i] = max(w[i], len(c))
    def line(cells):
        return "| " + " | ".join(
            (c.rjust(w[i]) if i in right else c.ljust(w[i]))
            for i, c in enumerate(cells)) + " |"
    sep = [("-" * (w[i] - 1) + ":") if i in right else ("-" * w[i])
           for i in range(len(headers))]
    print(line(headers))
    print("| " + " | ".join(sep) + " |")
    for r in rows:
        print(line(r))


def print_tables(name, labels, lat, wall, n_queries):
    # Throughput (aggregate over all cases; motis batch parallelizes queries)
    print("\n### %s throughput (whole batch)\n" % name)
    emit_table(
        ["engine", "queries", "wall_s", "q/s"],
        [[lbl, str(n_queries), "%.1f" % w,
          "%.2f" % (n_queries / w if w > 0 else 0.0)]
         for lbl, w in zip(labels, wall)],
        right={1, 2, 3})

    # Per-query routing-time latency (execute_time, ms) per case + engine
    print("\n### %s per-query latency (execute_time, ms)\n" % name)
    rows = []
    for label, per_bin in lat:
        for lbl, vals in zip(labels, per_bin):
            if not vals:
                continue
            avg = sum(vals) / len(vals)
            rows.append([label, lbl] +
                        ["%.0f" % v for v in (avg, pct(vals, 0.5),
                                              pct(vals, 0.75), pct(vals, 0.9),
                                              pct(vals, 0.99), max(vals))])
    emit_table(["case", "engine", "avg", "q50", "q75", "q90", "q99", "max"],
               rows, right={2, 3, 4, 5, 6, 7})


if __name__ == "__main__":
    main()
