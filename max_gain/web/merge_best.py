"""Per cell, the best route valid under the current road-walk rules, from the given run folders (first = preferred
on ties). Routes over a closed segment (every closures file vertmaxxer ships: the 9D stretch at Breakneck, abandoned
ways, private property, ...) are dropped."""
import glob, hashlib, json, os, re, shutil, sys
import numpy as np
from vertmaxxer.core import CLOSURES_DIR as CLOSURES
flags = {a for a in sys.argv[1:] if a.startswith("--")}
LOWEST = "--lowest" in flags  # keep the flattest valid route per cell instead
ROAD_RUNS = "--road-runs" in flags  # also reject the road-run exclusions (Manitou campus, Foundry Preserve climbs)
out, *srcs = [a for a in sys.argv[1:] if not a.startswith("--")]
pairs = json.load(open(os.path.join(CLOSURES, "breakneck_9d_2026-10.json")))["closed_segments"]
osm_nodes = json.load(open(os.path.join(os.path.dirname(__file__), "breakneck_9d_nodes.json")))
mids = np.array([[(osm_nodes[str(a)][0] + osm_nodes[str(b)][0]) / 2, (osm_nodes[str(a)][1] + osm_nodes[str(b)][1]) / 2] for a, b in pairs])
# Every other closure (abandoned ways, private property, ...), anywhere: the midpoints of their segments, with node
# coordinates kept in closure_nodes.json and looked up in OpenStreetMap when a closures file adds nodes.
HERE = os.path.dirname(os.path.abspath(__file__))
ab_pairs = [p for f in sorted(glob.glob(os.path.join(CLOSURES, "*.json"))) if "breakneck_9d" not in f
            for p in json.load(open(f))["closed_segments"]]
NODES_FILE = os.path.join(HERE, "closure_nodes.json")
ab_nodes = json.load(open(NODES_FILE)) if os.path.exists(NODES_FILE) else json.load(open(os.path.join(HERE, "abandoned_nodes.json")))
missing = sorted({n for p in ab_pairs for n in p} - {int(k) for k in ab_nodes})
if missing:
    from vertmaxxer.core import _overpass
    tag = hashlib.sha1(",".join(map(str, missing)).encode()).hexdigest()[:10]  # a new closure is a new query
    got = _overpass(f"[out:json][timeout:120];node(id:{','.join(map(str, missing))});out;", f"closure_nodes_{tag}")
    ab_nodes.update({str(e["id"]): [e["lat"], e["lon"]] for e in got["elements"]})
    json.dump(ab_nodes, open(NODES_FILE, "w"))
ab_ends = np.array([[ab_nodes[str(a)], ab_nodes[str(b)]] for a, b in ab_pairs])  # (segment, end, lat/lon)
M_PER_DEG = np.array([110540.0, 83000.0])


def runs_closed(pts, near_m=3.0, off_m=4.0):
    """Whether the track runs a closed segment end to end: within near_m of both its ends and within off_m of the
    line between them all the way (passing the junction where a closed way starts, or crossing one, doesn't)."""
    step = np.hypot(*(np.diff(pts, axis=0) * M_PER_DEG).T)  # filled in to 2 m apart, however the GPX was sampled
    pts = np.vstack([pts[i] + np.outer(np.arange(n) / n, pts[i + 1] - pts[i])
                     for i, n in enumerate(np.maximum(1, np.ceil(step / 2.0)).astype(int))] + [pts[-1:]])
    lo, hi = pts.min(0) - 0.0005, pts.max(0) + 0.0005
    for A, B in ab_ends[((ab_ends >= lo) & (ab_ends <= hi)).all(axis=(1, 2))]:
        ia = np.flatnonzero(np.hypot(*((pts - A) * M_PER_DEG).T) < near_m)
        ib = np.flatnonzero(np.hypot(*((pts - B) * M_PER_DEG).T) < near_m)
        AB = (B - A) * M_PER_DEG
        for i in ia:
            for j in ib:
                Q = (pts[min(i, j):max(i, j) + 1] - A) * M_PER_DEG
                t = np.clip(Q @ AB / max(AB @ AB, 1e-9), 0, 1)
                if np.hypot(*(Q - t[:, None] * AB).T).max() <= off_m:
                    return True
    return False

SCHOOL = np.array([[41.4192, -73.9423], [41.41929, -73.94202]])  # Manitou School's drive off 9D (road runs)
# The steep climbs out of the Foundry Preserve (road runs).
SCHOOL = np.vstack([SCHOOL, np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "foundry_climbs.npy"))])
# The private drive from the top of Moffatt Road to Healy Road (road runs).
SCHOOL = np.vstack([SCHOOL, [[41.42404, -73.93610], [41.42549, -73.93495], [41.42752, -73.93611]]])


def uses_closed(gpx):
    pts = np.array(re.findall(r'lat="([-\d.]+)" lon="([-\d.]+)"', open(gpx).read()), float)
    if ROAD_RUNS and (np.hypot((pts[None, :, 0] - SCHOOL[:, None, 0]) * 110540, (pts[None, :, 1] - SCHOOL[:, None, 1]) * 83000).min(1) < 8).any():
        return True
    if runs_closed(pts):
        return True
    if not ((np.abs(pts[:, 0] - 41.443) < 0.01) & (np.abs(pts[:, 1] + 73.977) < 0.01)).any():
        return False
    d = np.hypot((pts[None, :, 0] - mids[:, None, 0]) * 110540, (pts[None, :, 1] - mids[:, None, 1]) * 83000).min(1)
    return (d < 8).sum() >= 3

OVER_MI = 0.015  # a route may read this far over its row's distance: solver and stored-distance rounding (as build2)
EXCLUDED_END_ROADS = {"Mount Washington Auto Road", "Breakneck Road"}  # one-way routes may not end on these
sites = sorted({p.split("/")[-3] for s in srcs for p in glob.glob(f"{s}/*/cells/*.json")})
dropped = 0
for site in sites:
    os.makedirs(f"{out}/{site}/cells", exist_ok=True)
    os.makedirs(f"{out}/{site}/gpx", exist_ok=True)
    net = next((s for s in srcs if os.path.exists(f"{s}/{site}/network_p2p.json")), None)
    for f in ("network.json", "network_p2p.json"):
        if net:
            shutil.copy(f"{net}/{site}/{f}", f"{out}/{site}/{f}")
    keys = sorted({os.path.basename(p) for s in srcs for p in glob.glob(f"{s}/{site}/cells/*.json")})
    valid = {}  # cell file -> [(run, cell)] that pass the closure and end checks
    for k in keys:
        valid[k] = []
        for s in srcs:
            p = f"{s}/{site}/cells/{k}"
            if not os.path.exists(p):
                continue
            c = json.load(open(p))
            if "none" not in c and (uses_closed(f"{s}/{site}/{c['gpx']}")
                                    or c.get("end", "").split(" at ")[-1] in EXCLUDED_END_ROADS):
                dropped += 1
                continue
            valid[k].append((s, c))
    for k in keys:
        best = None
        for s, c in valid[k]:
            g = -1 if "none" in c else c["gain_ft"]
            if LOWEST and g >= 0:
                g = -g  # flatter is better
            elif LOWEST:
                g = -float("inf")
            if best is None or g > best[0]:
                best = (g, s, c)
        if best is None:
            continue
        g, s, c = best
        if not LOWEST:
            # The page shows a row's route only if it's within a mile under the row's distance: take the best that
            # fits, from any row of the shape (a route found for a longer row can be the best for a shorter one).
            fits = lambda x: "none" not in x and x["budget_mi"] - 1.0 <= x["dist_mi"] <= x["budget_mi"] + OVER_MI
            budget = next(x for _, x in valid[k])["budget_mi"]
            cands = [(x["gain_ft"], r, x) for kk, xs in valid.items() for r, x in xs
                     if "none" not in x and x["topology"] == c["topology"] and budget - 1.0 <= x["dist_mi"] <= budget + OVER_MI]
            if cands and not (fits(c) and c["gain_ft"] >= max(cands, key=lambda t: t[0])[0]):
                g, s, x = max(cands, key=lambda t: t[0])
                if x is not c:  # another row's route: relabeled for this row, not proven optimal for it
                    gpx = f"gpx/{site}_{os.path.splitext(k)[0]}.gpx"
                    shutil.copy(f"{s}/{site}/{x['gpx']}", f"{out}/{site}/{gpx}")
                    c = dict(x, label=c["label"], budget_mi=budget, proven=x["proven"] and x["budget_mi"] == budget,
                             gpx=gpx, file=os.path.basename(gpx))
                    json.dump(c, open(f"{out}/{site}/cells/{k}", "w"))
                    continue
                c = x
        json.dump(c, open(f"{out}/{site}/cells/{k}", "w"))
        if "none" not in c:
            shutil.copy(f"{s}/{site}/{c['gpx']}", f"{out}/{site}/{c['gpx']}")
print(f"{len(sites)} sites merged; {dropped} routes over closed or excluded segments dropped")
