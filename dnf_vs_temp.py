#!/usr/bin/env python3
"""
DNF rate vs race-day high temperature across a list of UltraSignup races.

For each race, every edition of the same event and distance is found from one or more seed
results dids (give several when the event was renamed or moved to a new UltraSignup event;
editions skipped for a different name are listed). Editions are kept only if their listing
records DNFs (>= 1 DNF and a rate >= --min-dnf-rate; many UltraSignup listings are
finishers-only). The race-day high is the ERA5-Land daily max (Open-Meteo) on the start date
at one point per race: LAT,LON if given, else the race's most common UltraSignup location
(e.g. "Dalton, GA") geocoded with OpenStreetMap Nominatim, else (or with --pin) its most
common course pin. The location is a town and can be miles from the course.

The fit is a binomial logistic with one intercept per race and a shared temperature slope,
so the slope comes from year-to-year variation within races, not from comparing a hot race
with a hard one. Its CI resamples editions within each race, since year-to-year scatter is
much larger than binomial noise.

Race spec:  [LABEL=]DID[,DID...][@LAT,LON]
Usage
  python3.13 dnf_vs_temp.py "MMT=131464" "Cruel Jewel=128792" "Virgil Crest=135280@42.5,-76.1"
  python3.13 dnf_vs_temp.py races.txt             # one spec per line, '#' comments
Requires: numpy, scipy, matplotlib. Reuses ultrasignup_dnf_model.py's fetch code and cache.
"""
import argparse, csv, json, os, re, sys, time, urllib.parse, urllib.request
from collections import Counter

import numpy as np
from scipy.special import expit

import ultrasignup_dnf_model as us

HERE = os.path.dirname(os.path.abspath(__file__))
us.CACHE = os.path.join(HERE, "cache")
# Validated categorical order (dataviz reference palette, light mode), one color per event.
COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
MARKERS = ["o", "s", "^", "D"]


def parse_spec(s):
    m = re.fullmatch(r"\s*(?:(.+?)\s*=\s*)?([\d,\s]+?)\s*(?:@\s*(-?[\d.]+)\s*,\s*(-?[\d.]+))?\s*", s)
    if not m: sys.exit(f"bad race spec {s.strip()!r}: needs an UltraSignup results did (the number in any "
                       "year's results_event.aspx?did=... link), as [LABEL=]DID[,DID...] with optional @LAT,LON")
    dids = [int(d) for d in m.group(2).split(",") if d.strip()]
    wx = (float(m.group(3)), float(m.group(4))) if m.group(3) else None
    return m.group(1), dids, wx


def geocode(place, refresh):
    """(lat, lon) of a free-text place via OpenStreetMap Nominatim (cached; <= 1 request/s), or None."""
    path = os.path.join(us.CACHE, "geocode", re.sub(r"[^a-z0-9]+", "_", place.lower()) + ".json")
    if refresh or not os.path.exists(path):
        url = "https://nominatim.openstreetmap.org/search?" + urllib.parse.urlencode(
            dict(q=place, format="json", limit=1))
        req = urllib.request.Request(url, headers={"User-Agent": "dnf-vs-temp/1.0 (research script)"})
        txt = urllib.request.urlopen(req, timeout=30).read().decode()
        os.makedirs(os.path.dirname(path), exist_ok=True)
        open(path, "w").write(txt)
        time.sleep(1)
    hits = json.load(open(path))
    return (float(hits[0]["lat"]), float(hits[0]["lon"])) if hits else None


def race_editions(label, dids, wx, use_pin, min_dnf_rate, min_starters, refresh):
    evs = us.editions(dids, refresh)
    label = label or evs[-1]["name"]
    counts = {}
    for ev in evs:
        st = Counter(r["status"] for r in us.load_results(label, [ev], refresh))
        n, d = st[us.FINISH] + st[us.DNF], st[us.DNF]
        why = ("no results listed" if n == 0 else f"{n} starters" if n < min_starters
               else f"{d} DNFs in {n} (finishers-only listing?)" if d == 0 or d / n < min_dnf_rate else None)
        if why: print(f"  {label} {ev['year']}: skipped, {why}", file=sys.stderr)
        else: counts[ev["did"]] = (n, d)
    kept = [ev for ev in evs if ev["did"] in counts]
    if not kept: return []
    src = "given"
    locs = Counter(ev["location"] for ev in evs if ev["location"])
    if wx is None and not use_pin and locs:   # one point per race: its most common location, geocoded
        place = locs.most_common(1)[0][0]
        wx, src = geocode(place, refresh), f"location: {place}"
        if wx is None: print(f"  {label}: couldn't geocode {place!r}; using the course pin", file=sys.stderr)
    if wx is None:                            # else its most common course pin
        pins = Counter(ev["pin"] for ev in evs if ev["pin"])
        if not pins: sys.exit(f"{label}: no location or course pin on any edition; give @LAT,LON")
        wx, src = pins.most_common(1)[0][0], "course pin"
    print(f"  {label}: weather at {wx[0]:.4f},{wx[1]:.4f} ({src})", file=sys.stderr)
    highs = us.race_highs(kept, wx, refresh)
    out = []
    for ev in kept:
        if ev["year"] not in highs: continue
        date, tmax, (lat, lon), elev = highs[ev["year"]]
        n, d = counts[ev["did"]]
        out.append(dict(race=label, year=ev["year"], did=ev["did"], date=date, location=ev["location"],
                        starters=n, dnf=d,
                        rate=d / n, tmax_f=tmax, lat=lat, lon=lon, wx_source=src, grid_elev_m=elev))
    return out


def fit(race_idx, t, n, d, nr, w=None):
    """Newton fit of logit p = a[race] + b*t on edition counts; returns (a, b)."""
    w = np.ones(len(t)) if w is None else w
    X = np.zeros((len(t), nr + 1)); X[np.arange(len(t)), race_idx] = 1; X[:, -1] = t
    th = np.zeros(nr + 1)
    for _ in range(100):
        p = expit(X @ th)
        H = X.T @ (X * (w * n * p * (1 - p))[:, None]) + 1e-8 * np.eye(nr + 1)
        step = np.linalg.solve(H, X.T @ (w * (d - n * p)))
        th += step
        if np.abs(step).max() < 1e-10: break
    return th[:-1], th[-1]


def weekends(rows, ri, km=25, days=3):
    """(weekend id, series id) per edition. A weekend joins editions of different races within km
    and days of each other; a series joins races that share any weekend."""
    def find(par, i):
        while par[i] != i: par[i] = par[par[i]]; i = par[i]
        return i
    m = len(rows); wk = list(range(m)); sr = list(range(ri.max() + 1))
    for i in range(m):
        for j in range(i + 1, m):
            a, b = rows[i], rows[j]
            if ri[i] == ri[j] or abs((a["date"] - b["date"]).days) > days: continue
            dy, dx = a["lat"] - b["lat"], (a["lon"] - b["lon"]) * np.cos(np.radians(a["lat"]))
            if 111.2 * np.hypot(dx, dy) <= km:
                wk[find(wk, i)] = find(wk, j); sr[find(sr, ri[i])] = find(sr, ri[j])
    return np.array([find(wk, i) for i in range(m)]), np.array([find(sr, k) for k in ri])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("races", nargs="*", help="[LABEL=]DID[,DID...][@LAT,LON], or a file of them")
    ap.add_argument("--file", help="file of race specs, one per line")
    ap.add_argument("--min-dnf-rate", type=float, default=0.03)
    ap.add_argument("--min-starters", type=int, default=10)
    ap.add_argument("--boot", type=int, default=2000, help="edition bootstrap reps")
    ap.add_argument("--out", default=os.path.join(HERE, "dnf_model_out", "dnf_vs_temp"),
                    help="output path prefix for .png and .csv")
    ap.add_argument("--pin", action="store_true",
                    help="weather at the course pin rather than the geocoded location")
    ap.add_argument("--refresh", action="store_true", help="re-download everything")
    a = ap.parse_args()

    specs = []
    for s in a.races + ([a.file] if a.file else []):
        if os.path.isfile(s): specs += [l.split("#")[0] for l in open(s) if l.split("#")[0].strip()]
        else: specs.append(s)
    if not specs: ap.error("give at least one race")

    rows, labels = [], []
    for s in specs:
        label, dids, wx = parse_spec(s)
        r = race_editions(label, dids, wx, a.pin, a.min_dnf_rate, a.min_starters, a.refresh)
        if not r: print(f"  {label or dids}: no usable editions", file=sys.stderr); continue
        labels.append(r[0]["race"]); rows += r
    if not rows: sys.exit("No usable editions.")

    ri = np.array([labels.index(r["race"]) for r in rows])
    T = np.array([r["tmax_f"] for r in rows]); n = np.array([r["starters"] for r in rows], float)
    d = np.array([r["dnf"] for r in rows], float); t0 = T.mean(); t = (T - t0) / 10
    nr = len(labels)
    alpha, beta = fit(ri, t, n, d, nr)

    # Bootstrap: resample editions within each race (races with one edition carry no slope info).
    # Editions sharing a weekend (e.g. a 100 and a 50) share weather and conditions, so they are
    # drawn together, within each series of races that share any weekend.
    wk, series = weekends(rows, ri)
    shared = sum(np.sum(wk == x) > 1 for x in set(wk))
    if shared: print(f"  {shared} weekends hold more than one listed race; resampled together", file=sys.stderr)
    if len(set(wk)) < 10:
        print(f"  WARNING: only {len(set(wk))} independent race weekends; the bootstrap CI is not "
              "trustworthy (resamples with no temperature contrast pull it toward x1.0)", file=sys.stderr)
    strata = [[np.flatnonzero(wk == x) for x in sorted(set(wk[series == s]))] for s in sorted(set(series))]
    rng = np.random.default_rng(0); B = []
    for _ in range(a.boot):
        w = np.zeros(len(t))
        for st in strata:
            for j in rng.integers(len(st), size=len(st)): w[st[j]] += 1
        B.append(fit(ri, t, n, d, nr, w)[1])
    groups = [np.flatnonzero(ri == k) for k in range(nr)]
    lo, hi = np.percentile(B, [2.5, 97.5])
    p = expit(alpha[ri] + beta * t)
    disp = np.sum((d - n * p) ** 2 / (n * p * (1 - p))) / max(len(t) - nr - 1, 1)

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out + ".csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]) + ["fitted_rate"])
        wr.writeheader()
        for r, pf in zip(rows, p): wr.writerow({**r, "rate": round(r["rate"], 4), "fitted_rate": round(pf, 4)})

    print(f"\n{'race':24s} {'location':22s} {'eds':>4s} {'starts':>7s} {'DNF%':>6s} {'high F range':>13s}")
    for k, lab in enumerate(labels):
        g = groups[k]
        loc = Counter(rows[i]["location"] for i in g).most_common(1)[0][0]
        print(f"{lab[:24]:24s} {loc[:22]:22s} {len(g):4d} {int(n[g].sum()):7d} "
              f"{100 * d[g].sum() / n[g].sum():6.1f} {T[g].min():6.0f}-{T[g].max():<6.0f}")
    print(f"\nShared slope: DNF odds x{np.exp(beta):.2f} per +10 F "
          f"(95% edition-bootstrap CI {np.exp(lo):.2f}-{np.exp(hi):.2f}); "
          f"{len(t)} editions, {nr} races; Pearson dispersion {disp:.1f} (1 = binomial)")
    print(f"Wrote {a.out}.csv")

    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rc = os.path.join(HERE, "matplotlibrc")      # the repo's style, whatever the working directory
    if os.path.exists(rc): matplotlib.rc_file(rc)
    tex = plt.rcParams["text.usetex"]
    esc = (lambda s: re.sub(r"([&%#_])", r"\\\1", s)) if tex else (lambda s: s)
    fix = lambda s: (s.replace("°", "$^\\circ$").replace("∝", "$\\propto$").replace("×", "$\\times$")
                     .replace("–", "--")) if tex else s
    fig, ax = plt.subplots(figsize=(7.5, 4.5)); ax.set_box_aspect(1)
    smax = n.max()
    order = list(dict.fromkeys(series[groups[k][0]] for k in range(nr)))   # events, in listed order
    sib = [[k for k in range(nr) if series[groups[k][0]] == s] for s in order]
    for k, lab in enumerate(labels):
        g = groups[k]; e = order.index(series[g[0]])
        c = COLORS[e % 8]                                # color = event, marker = distance;
        mk = MARKERS[(sib[e].index(k) + 2 * (e // 8)) % len(MARKERS)]   # past 8 events, shift markers
        ax.scatter(T[g], 100 * d[g] / n[g], s=8 + 60 * n[g] / smax, color=c, marker=mk,
                   edgecolors="white", linewidths=0.6, zorder=3,
                   label=esc(f"{lab} ({len(g)} yrs, {int(n[g].sum())} starts)"))
        if len(g) > 1:
            x = np.linspace(T[g].min(), T[g].max(), 50)
            ax.plot(x, 100 * expit(alpha[k] + beta * (x - t0) / 10), color=c, lw=1.5, zorder=2)
    ax.set_xlabel(fix("Race-day high (°F)")); ax.set_ylabel(esc("DNF rate (%)"))
    ax.set_ylim(bottom=0)
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1), fontsize=7, title_fontsize=8, alignment="left",
              title=fix(esc(f"DNF odds ×{np.exp(beta):.2f} per +10°F\n"
                            f"(95% CI {np.exp(lo):.2f}–{np.exp(hi):.2f})\n"
                            "area ∝ starters; lines share one slope")))
    fig.savefig(a.out + ".png", dpi=200, bbox_inches="tight")
    print(f"Wrote {a.out}.png")


if __name__ == "__main__":
    main()
