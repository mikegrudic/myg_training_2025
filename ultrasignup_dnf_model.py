#!/usr/bin/env python3
"""
P(DNF) at any UltraSignup race (the target) from a runner's finish times at one or more
reference races, the race-day high temperature and age.

Pipeline
  1. From each seed results page, discover every year of the same event and distance (years
     whose page title names a different distance are skipped and listed), then download each
     year's results JSON. Everything is cached in ./cache.
  2. Resolve identities across all races together: normalized name + a small alias table,
     split by birth-year consistency (race year - age, +/-2).
  3. Estimate each adjusted reference race's year difficulty with a two-way fixed-effects
     model on log finish time (runners who finished it >= 2 years), and scale its times to an
     average year.
  4. Model only target years whose listing records DNFs (>= 1 DNF and a DNF rate of at least
     --min-dnf-rate; UltraSignup often lists finishers only). For each target start (finish or
     DNF; DNS dropped), attach the runner's nearest-in-days finish at each reference race,
     within --max-gap years (ties go to the earlier race). Convert each reference to the first
     reference's time scale by the same-runner median ratio and take the geometric mean.
  5. Fit logistic shapes that can't bend back up for fast runners (linear, hinge, power), each
     with race-day high and age as intercept shifts; select by leave-one-target-year-out
     log-likelihood; report P(DNF) with two-way (runner x target year) bootstrap CIs.
  6. Race-day high: ERA5-Land daily max via Open-Meteo, at the start date, at the course pin on
     each year's UltraSignup page unless --wx is given. Only the point's consistency across
     years matters for the fit, but a --temp forecast must be for the same point and model.

Picking reference races: they need many target starters with finish times within --max-gap
years. --suggest-refs ranks candidates from UltraSignup runner histories of target starters.

Usage
  python3.13 ultrasignup_dnf_model.py                                # Manitou's preset
  python3.13 ultrasignup_dnf_model.py --temp 80
  python3.13 ultrasignup_dnf_model.py --target 128792 --suggest-refs 150
  python3.13 ultrasignup_dnf_model.py --target 128792 --ref a=111250 --ref b=110936 \\
      --my a=7:41@2026 --my-age 34
Requires: numpy, scipy. Optional: matplotlib (for plots).
"""
import argparse, csv, json, math, os, random, re, sys, time, unicodedata, urllib.parse, urllib.request
from collections import Counter, defaultdict
from datetime import datetime

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

BASE = "https://ultrasignup.com"
CACHE = "cache"
FINISH, DNF, DNS = 1, 2, 3
TARGET = "target"
MIN_REPEAT = 10    # repeat finishers needed to estimate a year effect; other years' times are dropped
# Same person, different spelling across years (verified by birth year).
ALIASES = {"sebastien|roder": "sebastian|roder",
           "lee|willet": "lee|willett",
           "nichole|ellis": "nicole|ellis"}
# Seeds are any year's results did; wx is (lat, lon, label) or None for the page's course pin.
PRESETS = {
    "manitou": dict(
        target=[110936, 82239],                  # moved to a new UltraSignup event in 2023
        refs={"ct": [111250], "bp": [128950]},   # Cat's Tail Trail Marathon, Breakneck Point 42K
        adjust=["bp"],                           # Cat's Tail year effects barely change the fit
        wx=(42.15, -74.15, "Elka Park"),         # on the Devil's Path section, not the start
        my=["ct=7:41:58@2026", "bp=8:11:49@2026"], age=34),
}


# ----------------------------------------------------------------------------- fetch
def get(url, path, refresh=False):
    if not refresh and os.path.exists(path) and os.path.getsize(path) > 0:
        cached = open(path, encoding="utf-8").read()
        if cached.strip() != "[]":                         # empty = results not posted yet; retry
            return cached
    os.makedirs(os.path.dirname(path), exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (research script)"})
    for attempt in range(4):
        try:
            txt = urllib.request.urlopen(req, timeout=30).read().decode("utf-8", "replace")
            open(path, "w", encoding="utf-8").write(txt)
            time.sleep(0.5)                                 # be polite
            return txt
        except Exception:
            if attempt == 3:
                raise
            time.sleep(2 * (attempt + 1))


def event(did, refresh=False):
    """Year, event + distance name, start date, course pin and linked years from a results page;
    None if the page isn't results (e.g. a future edition's entrant list)."""
    html = get(f"{BASE}/results_event.aspx?did={did}", f"{CACHE}/events/{did}.html", refresh)
    title = re.sub(r"\s+", " ", re.search(r"<title>(.*?)</title>", html, re.S).group(1)).strip()
    m = re.match(r"(\d{4}) (.*?) - Results$", title)
    if not m:
        print(f"  skipped did {did}: {title!r} is not a results page", file=sys.stderr); return None
    start = re.search(r'"start":\s*"(\w+ \d{1,2}, \d{4})', html)
    pin = re.search(r"google\.com/maps\?q=(-?[\d.]+),\s*(-?[\d.]+)", html)
    loc = re.search(r'"location":\s*"([^"]*)"', html)
    return dict(did=did, year=int(m.group(1)), name=m.group(2).replace("’", "'"),
                date=datetime.strptime(start.group(1), "%B %d, %Y").date(),
                pin=(float(pin.group(1)), float(pin.group(2))) if pin else None,
                location=loc.group(1).strip() if loc else "",
                links=[int(d) for d in re.findall(r"results_event\.aspx\?did=(\d+)'\s*>\s*\d{4}\s*<", html)])


def editions(seeds, refresh):
    """[event] for the seeds plus every linked year whose page names the same event and distance."""
    evs = {s: event(s, refresh) for s in seeds}
    if None in evs.values(): sys.exit("A seed did isn't a results page; seed with a past edition.")
    names = {e["name"].lower() for e in evs.values()}
    for e in list(evs.values()):
        for did in e["links"]:
            if did in evs: continue
            ev = event(did)
            if ev is None: continue
            if ev["name"].lower() in names: evs[did] = ev
            else: print(f"  skipped {ev['year']} {ev['name']} (did {did}): not the seed's distance", file=sys.stderr)
    return sorted(evs.values(), key=lambda e: (e["year"], e["did"]))


def load_results(race, evs, refresh):
    rows = []
    for ev in evs:
        data = json.loads(get(f"{BASE}/service/events.svc/results/{ev['did']}/1/json",
                              f"{CACHE}/fields/{ev['did']}.json", refresh))
        for r in data:
            rows.append(dict(race=race, year=ev["year"], date=ev["date"], first=r.get("firstname") or "",
                             last=r.get("lastname") or "", age=r.get("age") or 0,
                             status=r.get("status"), secs=int(r.get("time") or 0) / 1000))
    return rows


def race_highs(evs, wx, refresh):
    """{year: (date, race-day high F, (lat, lon), grid elevation m)} for the target's editions."""
    out = {}
    for ev in evs:
        lat, lon = wx[:2] if wx else (ev["pin"] or (None, None))
        if lat is None: sys.exit(f"No course pin on did {ev['did']}; give --wx LAT,LON")
        url = (f"https://archive-api.open-meteo.com/v1/archive?latitude={lat}&longitude={lon}"
               f"&start_date={ev['date']}&end_date={ev['date']}&daily=temperature_2m_max"
               "&temperature_unit=fahrenheit&timezone=auto&models=era5_land")
        j = json.loads(get(url, f"{CACHE}/wx/era5land_tmax_{lat:.4f}_{lon:.4f}_{ev['date']}.json", refresh))
        v = j["daily"]["temperature_2m_max"][0]
        if v is None: print(f"  no ERA5-Land high yet for {ev['date']}", file=sys.stderr); continue
        out[ev["year"]] = (ev["date"], v, (lat, lon), j["elevation"])
    return out


# ----------------------------------------------------------------------- identities
def norm(s):
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z]", "", s)


def resolve_people(rows):
    """Assign a person id: name key, split into clusters of consistent birth year."""
    by = defaultdict(list)
    for r in rows:
        k = norm(r["first"]) + "|" + norm(r["last"])
        by[ALIASES.get(k, k)].append(r)
    pid = 0
    for k, rs in by.items():
        clusters = []
        for r in sorted([r for r in rs if r["age"] > 0], key=lambda r: r["year"] - r["age"]):
            b = r["year"] - r["age"]
            for c in clusters:
                if abs(b - c["b"]) <= 2:
                    c["rows"].append(r); break
            else:
                clusters.append({"b": b, "rows": [r]})
        unaged = [r for r in rs if r["age"] <= 0]
        if unaged:
            if len(clusters) <= 1:
                if not clusters: clusters.append({"b": None, "rows": []})
                clusters[0]["rows"] += unaged
            # else: ambiguous, unaged rows left unassigned (excluded)
        for c in clusters:
            pid += 1
            for r in c["rows"]:
                r["pid"] = pid; r["name"] = f'{r["first"]} {r["last"]}'
    return [r for r in rows if "pid" in r]


# ------------------------------------------------------------------ year effects
def year_effects(rows, race):
    """{year: (log-time effect vs the average year, SE, repeat finishers)} for one race."""
    fin = [r for r in rows if r["race"] == race and r["status"] == FINISH and r["secs"] > 0]
    n = Counter(r["pid"] for r in fin)
    R = [r for r in fin if n[r["pid"]] >= 2]
    people = sorted({r["pid"] for r in R}); years = sorted({r["year"] for r in R})
    if len(years) < 2: return {}
    pi = {p: i for i, p in enumerate(people)}; ref = years[0]; oth = years[1:]
    X = np.zeros((len(R), len(people) + len(oth))); y = np.log([r["secs"] for r in R])
    for i, r in enumerate(R):
        X[i, pi[r["pid"]]] = 1
        if r["year"] != ref: X[i, len(people) + oth.index(r["year"])] = 1
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    res = y - X @ b; s2 = res @ res / (len(R) - np.linalg.matrix_rank(X))
    cov = s2 * np.linalg.pinv(X.T @ X)
    C = np.zeros((len(years), X.shape[1]))
    for i, yr in enumerate(years):
        if yr != ref: C[i, len(people) + oth.index(yr)] = 1
    C -= C.mean(axis=0)                                  # effects relative to average year
    eff, se = C @ b, np.sqrt(np.diag(C @ cov @ C.T))
    n_yr = Counter(r["year"] for r in R)
    return {yr: (float(e), float(s), n_yr[yr]) for yr, e, s in zip(years, eff, se) if n_yr[yr] >= MIN_REPEAT}


# --------------------------------------------------------------------- build starts
def build_starts(rows, refs, eff, years, max_gap):
    """Target starts in the given years, with each reference race's nearest finish in hours
    (year-adjusted where eff has that race), or None if none within max_gap years."""
    fins = {k: defaultdict(list) for k in refs}
    for r in rows:
        k = r["race"]
        if k in fins and r["status"] == FINISH and r["secs"] > 0 and (k not in eff or r["year"] in eff[k]):
            fins[k][r["pid"]].append(r)
    starts, n_none = [], 0
    for m in rows:
        if m["race"] != TARGET or m["status"] not in (FINISH, DNF) or m["year"] not in years: continue
        s = dict(pid=m["pid"], name=m["name"], year=m["year"], dnf=int(m["status"] == DNF), age=m["age"])
        days = lambda r: (r["date"] - m["date"]).days
        for k in refs:
            c = min(fins[k][m["pid"]], key=lambda r: (abs(days(r)), days(r)), default=None)
            ok = c is not None and abs(days(c)) <= 365 * max_gap
            s[f"{k}_year"] = c["year"] if ok else None
            s[f"{k}_raw_h"] = c["secs"] / 3600 if ok else None
            s[f"{k}_h"] = c["secs"] / 3600 / math.exp(eff[k][c["year"]][0] if k in eff else 0.0) if ok else None
        if all(s[f"{k}_h"] is None for k in refs):
            n_none += 1; continue
        starts.append(s)
    return starts, n_none


def combine(*hours):
    """Equivalent time: the geometric mean of whichever times are present."""
    v = [h for h in hours if h is not None]
    return math.exp(sum(map(math.log, v)) / len(v)) if v else None


# ---------------------------------------------------------------------------- models
def make_models(ref, lo, hi):
    """Candidate shapes in time t (hours), centred on ref, hinge knot kept within [lo, hi].
    None can bend back up for fast runners: quadratic-log and spline forms fit held-out years
    about as well at Manitou's but turned up at fast times in most bootstrap resamples.
    Returns {name: (k, predictor(theta, t) -> p, starting points)}, knot(u), exponent(u)."""
    knot = lambda u: lo + (hi - lo) * expit(u)
    pw = lambda u: 0.1 + 14.9 * expit(u)                # power exponent, kept within 0.1-15
    s = 1 / ref                                         # starting slopes scale with 1 / typical time
    return {
        "logistic, linear time": (2, lambda th, t: expit(th[0] + th[1] * (t - ref)), [[-1.3, 5.4 * s]]),
        "logistic, hinge time":  (3, lambda th, t: expit(th[0] + th[1] * np.maximum(0.0, t - knot(th[2]))),
                                  [[-2.5, 9.2 * s, 0.0], [-2.5, 7.7 * s, -1.0], [-2.5, 11.5 * s, 1.0]]),
        "logistic, power time":  (3, lambda th, t: expit(th[0] + th[1] * ((t / ref) ** pw(th[2]) - 1) / pw(th[2])),
                                  [[-1.3, 5.5, -2.74], [-1.3, 5.5, -1.04], [-1.3, 5.5, 0.08]]),
    }, knot, pw


def nll(th, f, t, y):
    p = np.clip(f(th, t), 1e-12, 1 - 1e-12)
    return -np.sum(y * np.log(p) + (1 - y) * np.log(1 - p))


def fit(model, t, y, Z):
    """MLE of a model whose intercept is shifted by covariates Z (n x q) @ theta[k:]."""
    k, f0, x0s = model
    f = lambda th, t: f0([th[0] + Z @ th[k:]] + list(th[1:k]), t)
    best = min((minimize(nll, list(x0) + [0.0] * Z.shape[1], args=(f, t, y), method="Nelder-Mead",
                         options={"maxiter": 20000, "xatol": 1e-8, "fatol": 1e-10}) for x0 in x0s),
               key=lambda r: r.fun)
    return best.x, best.fun


def shift(model, th, z):
    """Parameters of a covariate fit, as a plain model at covariate values z."""
    k = model[0]
    return np.r_[th[0] + np.dot(z, th[k:]), th[1:k]]


def boot(model, t, y, pids, yrs, n, rng, Z):
    """Two-way pigeonhole bootstrap (slightly conservative): starts share both runner
    traits and race-day conditions, so resample runners and target years
    independently and weight each start by the product of the two draw counts."""
    upid, pinv = np.unique(pids, return_inverse=True)
    uyr, yinv = np.unique(yrs, return_inverse=True)
    B = []
    for _ in range(n):
        w = (np.bincount(rng.integers(len(upid), size=len(upid)), minlength=len(upid))[pinv] *
             np.bincount(rng.integers(len(uyr), size=len(uyr)), minlength=len(uyr))[yinv])
        ii = np.repeat(np.arange(len(y)), w)
        B.append(fit(model, t[ii], y[ii], Z[ii])[0])
    return np.array(B)


def loyo(model, t, y, yrs, Z):
    """Leave-one-target-year-out log-likelihood."""
    k, f0, _ = model; tot = 0.0
    for v in np.unique(yrs):
        tr, te = yrs != v, yrs == v
        th, _ = fit(model, t[tr], y[tr], Z[tr])
        p = np.clip(f0([th[0] + Z[te] @ th[k:]] + list(th[1:k]), t[te]), 1e-12, 1 - 1e-12)
        tot += np.sum(y[te] * np.log(p) + (1 - y[te]) * np.log(1 - p))
    return tot


def p_ci(f, th, B, x):
    lo, hi = np.percentile([f(b, x) for b in B], [2.5, 97.5])
    return f"P(DNF)={f(th, x):.1%} [{lo:.1%}-{hi:.1%}]"


def plot_curves(path, curves, f, xlabel, ylabel, title=None):
    """curves: [(label, color, t, y, B_th)]; each gets its bootstrap median, 95% band and jittered starts."""
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    tex = plt.rcParams["text.usetex"]
    esc = (lambda s: re.sub(r"([&%#_])", r"\\\1", s)) if tex else (lambda s: s)
    deg = "$^\\circ$" if tex else "°"
    fix = lambda s: s.replace("°", deg)
    fig, ax = plt.subplots(figsize=(4.5, 4.5)); ax.set_box_aspect(1)
    jrng = np.random.default_rng(1)
    for label, color, t, y, B in curves:
        fine = np.linspace(t.min(), t.max(), 200)
        flo, fmed, fhi = np.percentile([f(b, fine) for b in B], [2.5, 50, 97.5], axis=0)
        ax.fill_between(fine, flo, fhi, facecolor=color, edgecolor=color, alpha=.3, lw=1, label=fix(esc(label)))
        ax.plot(fine, fmed, color=color, lw=2)
        ax.scatter(t, y + (jrng.random(len(y)) - .5) * .04, s=8, alpha=.35, color=color)
    ax.set_xlabel(esc(xlabel)); ax.set_ylabel(esc(ylabel)); ax.set_ylim(-.05, 1.05)
    ax.legend(loc="center left", title=esc("95% bootstrap interval") + (f"\n{fix(esc(title))}" if title else ""))
    fig.tight_layout(); fig.savefig(path, dpi=200); plt.close(fig)


# One-hue red ramp, light (cool day) to dark (hot day), even OKLab lightness steps; lightest clears 2:1 on white.
TEMP_RAMP = ["#fd8078", "#eb514f", "#c92e33", "#a3091b", "#77010f"]


def plot_temp_family(path, temps, t, y, tobs, days, B_at, f, xlabel, ylabel, title, mine=None):
    """Bootstrap-median P(DNF) curves at a few race-day highs on one ordinal ramp, each drawn over the
    middle 95% of times among starts on race days within 5F of it (the nearest days if none), plus the
    median and 95% interval with the race-day high unknown: bootstrap draws pooled over the observed
    race-day highs `days`, one per year. B_at(T): bootstrap parameters at high T."""
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, Normalize
    from matplotlib.patches import Patch
    from matplotlib.ticker import FuncFormatter, MultipleLocator
    tex = plt.rcParams["text.usetex"]
    esc = (lambda s: re.sub(r"([&%#_])", r"\\\1", s)) if tex else (lambda s: s)
    fix = lambda s: s.replace("°", "$^\\circ$" if tex else "°")
    ramp = [TEMP_RAMP[round(i * (len(TEMP_RAMP) - 1) / max(1, len(temps) - 1))] for i in range(len(temps))]
    cmap, norm = LinearSegmentedColormap.from_list("heat", ramp), Normalize(temps[0], temps[-1], clip=True)
    ink = "#0b0b0b"
    fig, ax = plt.subplots(figsize=(4.5, 4.5)); ax.set_box_aspect(1)
    jrng = np.random.default_rng(1)
    ax.scatter(t, y + (jrng.random(len(y)) - .5) * .04, s=8, alpha=.35, c=cmap(norm(tobs)), lw=0, zorder=1)
    if mine:
        ax.axvline(mine, color="#898781", lw=1, ls=(0, (2, 2)), zorder=1)
        ax.text(mine, 1.01, f"you, {hm(mine)}", transform=ax.get_xaxis_transform(), ha="center", va="bottom",
                color="#52514e", fontsize=8)
    fine = np.linspace(*np.percentile(t, [2.5, 97.5]), 200)
    pooled = np.concatenate([[f(b, fine) for b in B_at(T)] for T in days])
    plo, pmed, phi = np.percentile(pooled, [2.5, 50, 97.5], axis=0)
    ax.fill_between(fine, plo, phi, color="#c3c2b7", alpha=.45, lw=0, zorder=2)
    handles = ax.plot(fine, pmed, color=ink, lw=2.5, zorder=4, label=esc("Race-day high unknown"))
    if mine:
        pm = np.concatenate([[f(b, mine) for b in B_at(T)] for T in days])
        ax.plot(mine, np.median(pm), "o", ms=5, color=ink, mec="white", mew=1.5, zorder=5)
    for T, color in sorted(zip(temps, ramp), reverse=True):
        d = np.abs(tobs - T); sel = d <= max(5, d.min())
        lo_x, hi_x = np.percentile(t[sel], [2.5, 97.5])
        x = np.linspace(lo_x, hi_x, 200); B = B_at(T)
        handles += ax.plot(x, np.median([f(b, x) for b in B], axis=0), color=color, lw=1.5, zorder=3,
                           label=fix(f"{T}°F"))
        if mine and lo_x <= mine <= hi_x:
            ax.plot(mine, np.median([f(b, mine) for b in B]), "o", ms=4, color=color, mec="white", mew=1.2, zorder=5)
    handles.append(Patch(color="#c3c2b7", alpha=.45, lw=0, label=esc("95% interval, race-day high unknown")))
    ax.xaxis.set_major_locator(MultipleLocator(1)); ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: hm(v)))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{100 * v:.0f}" + (r"\%" if tex else "%")))
    ax.set_xlabel(esc(xlabel)); ax.set_ylabel(esc(ylabel)); ax.set_ylim(-.05, 1.05)
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(0, .93), fontsize=8, title_fontsize=8,
              title=fix(esc(title)), alignment="left")
    fig.tight_layout(); fig.savefig(path, dpi=200); plt.close(fig)


def hm(h): m = int(round(h * 60)); return f"{m//60}:{m%60:02d}"


def short(name):
    """Event name without its distance suffix, for plot labels."""
    return re.sub(r"\s+[\d.]+\s*-?\s*(k|km|mi|miles?|miler)\b.*$", "", name, flags=re.I) or name


def parse_hm(s):
    """h:mm or h:mm:ss -> hours."""
    p = [int(v) for v in s.split(":")]
    return p[0] + p[1] / 60 + (p[2] / 3600 if len(p) > 2 else 0)


def describe(name, th, ref, knot, pw):
    if name == "logistic, linear time":
        return f"logit P = {th[0]:.3f} + {th[1]:.3f}*(t - {hm(ref)})    [OR per 30 min = {math.exp(th[1]/2):.2f}]"
    if name == "logistic, hinge time":
        return (f"logit P = {th[0]:.3f} + {th[1]:.3f}*max(0, t - {hm(knot(th[2]))})    [P = {expit(th[0]):.1%} "
                f"up to the knot; OR per 30 min after it = {math.exp(th[1]/2):.2f}]")
    return f"logit P = {th[0]:.3f} + {th[1]:.3f}*((t/{hm(ref)})^p - 1)/p,  p = {pw(th[2]):.2f}"


def slug(s):
    return re.sub(r"[^a-z0-9]+", "_", unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower()).strip("_")


# ------------------------------------------------------------------ reference search
def suggest_refs(rows, tevs, years, n, max_gap, refresh, rng):
    """Rank events by how many sampled target starts have a finish there within max_gap years,
    from UltraSignup runner histories (cached in cache/hist)."""
    tdids = {e["did"] for e in tevs}
    ms = [r for r in rows if r["race"] == TARGET and r["status"] in (FINISH, DNF) and r["year"] in years]
    people = sorted({(r["first"], r["last"]) for r in ms})
    sample = set(rng.sample(people, min(n, len(people))))
    ms = [r for r in ms if (r["first"], r["last"]) in sample]
    hist = {}
    for i, (fn, ln) in enumerate(sorted(sample)):
        url = f"{BASE}/service/events.svc/history/{urllib.parse.quote(fn)}/{urllib.parse.quote(ln)}/"
        try: j = json.loads(get(url, f"{CACHE}/hist/{norm(fn)}_{norm(ln)}.json", refresh))
        except Exception: continue
        # the person whose results include the target (same-name people share the endpoint)
        mine = [p for p in j if any(x.get("event_distance_id") in tdids for x in p.get("Results") or [])]
        hist[(fn, ln)] = [x for p in mine for x in p["Results"] if x.get("status") == FINISH]
        if i % 25 == 24: print(f"  histories {i + 1}/{len(sample)}", file=sys.stderr)
    cover, did_of = defaultdict(set), {}
    for m in ms:
        for x in hist.get((m["first"], m["last"]), []):
            d = datetime.strptime(x["eventdate"].split()[0], "%m/%d/%Y").date()
            name = re.sub(r"^\d{4}\s+", "", x["eventname"]).replace("’", "'")
            if x["event_distance_id"] in tdids or abs((d - m["date"]).days) > 365 * max_gap: continue
            cover[name].add(id(m))
            did_of[name] = max(did_of.get(name, (0, 0)), (d.year, x["event_distance_id"]))
    print(f"\n=== Candidate reference races ({len(ms)} target starts by {len(sample)} sampled runners) ===")
    print("  share of starts with a finish within the gap   latest did   event")
    for name, c in sorted(cover.items(), key=lambda kv: -len(kv[1]))[:25]:
        print(f"  {len(c) / len(ms):6.0%} ({len(c):4d})          {did_of[name][1]:>10}   {name}")
    print("\n  Prefer races with fixed courses and many repeat runners; use the did as --ref KEY=DID.")


# ------------------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preset", default="manitou", choices=sorted(PRESETS),
                    help="defaults for the options below; not used when --target is given")
    ap.add_argument("--target", help="target race: any year's UltraSignup results did(s), comma-separated")
    ap.add_argument("--ref", action="append", metavar="KEY=DID[,DID]",
                    help="reference race (repeatable); the first sets the time scale")
    ap.add_argument("--adjust", help="reference keys to adjust for year effects, comma-separated, "
                    "or all/none (default: all, or the preset's)")
    ap.add_argument("--my", action="append", metavar="KEY=H:MM[:SS][@YEAR]",
                    help="your time at a reference race (repeatable); the year is needed for adjusted races")
    ap.add_argument("--my-age", type=float, help="your age on race day (default: preset, else median starter)")
    ap.add_argument("--wx", metavar="LAT,LON[,LABEL]", help="weather point (default: preset, else course pin)")
    ap.add_argument("--temp", type=float, help="race-day high (F, at the weather point); default: average race day")
    ap.add_argument("--years", help="target years to model, comma-separated (default: DNF-recording years)")
    ap.add_argument("--min-dnf-rate", type=float, default=0.03,
                    help="lowest listed DNF rate for a target year to count as recording DNFs")
    ap.add_argument("--max-gap", type=float, default=2,
                    help="max years between a target start and a reference time used for it")
    ap.add_argument("--suggest-refs", type=int, metavar="N",
                    help="rank candidate reference races from N sampled target runners' histories, then exit")
    ap.add_argument("--out", help="output directory (default: dnf_model_out/<target>)")
    ap.add_argument("--boot", type=int, default=2000, help="runner x year bootstrap reps")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--refresh", action="store_true", help="re-download everything")
    a = ap.parse_args()

    P = dict(PRESETS[a.preset]) if not a.target else dict(refs={}, adjust=None, wx=None, my=[], age=None)
    tseeds = [int(d) for d in a.target.split(",")] if a.target else P["target"]
    refs = ({k: [int(d) for d in v.split(",")] for k, v in (r.split("=", 1) for r in a.ref)} if a.ref
            else P["refs"])
    if TARGET in refs: sys.exit(f"'{TARGET}' is reserved; pick another reference key.")
    adj = a.adjust if a.adjust is not None else (",".join(P["adjust"]) if P["adjust"] is not None else "all")
    adjust = set(refs) if adj == "all" else set() if adj == "none" else set(adj.split(","))
    if adjust - set(refs): sys.exit(f"--adjust names unknown references: {sorted(adjust - set(refs))}")
    if a.wx:
        w = a.wx.split(","); wx = (float(w[0]), float(w[1]), w[2] if len(w) > 2 else f"{w[0]}, {w[1]}")
    else:
        wx = P["wx"]
    my = a.my if a.my is not None else (P["my"] if not a.ref else [])
    my_age = a.my_age if a.my_age is not None else (P["age"] if not a.ref else None)

    print("Fetching results...", file=sys.stderr)
    tevs = editions(tseeds, a.refresh)
    tname = tevs[-1]["name"]
    revs = {k: editions(v, a.refresh) for k, v in refs.items()}
    rname = {k: e[-1]["name"] for k, e in revs.items()}
    rows = load_results(TARGET, tevs, a.refresh)
    for k, e in revs.items(): rows += load_results(k, e, a.refresh)
    rows = resolve_people(rows)

    # which target years list DNFs
    cnt = defaultdict(Counter)
    for r in rows:
        if r["race"] == TARGET: cnt[r["year"]][r["status"]] += 1
    rate = lambda c: c[DNF] / max(1, c[FINISH] + c[DNF])
    years = ([int(v) for v in a.years.split(",")] if a.years
             else [yr for yr, c in sorted(cnt.items()) if c[DNF] >= 1 and rate(c) >= a.min_dnf_rate])
    print(f"\n=== {tname}: UltraSignup listings ===\n  year  finish  DNF  DNS  other  DNF rate")
    for yr, c in sorted(cnt.items()):
        oth = sum(c.values()) - c[FINISH] - c[DNF] - c[DNS]
        print(f"  {yr}  {c[FINISH]:6d} {c[DNF]:4d} {c[DNS]:4d} {oth:6d}  {rate(c):7.1%}"
              + ("  used" if yr in years else ""))
    print("  UltraSignup often omits DNFs: check the used years' counts against the race's own results.")
    if not years: sys.exit("No target year lists DNFs; nothing to model.")

    if a.suggest_refs:
        suggest_refs(rows, tevs, years, a.suggest_refs, a.max_gap, a.refresh, random.Random(a.seed))
        return
    if not refs: sys.exit("Give at least one --ref (try --suggest-refs N to find candidates).")

    eff = {}
    for k in sorted(adjust):
        eff[k] = year_effects(rows, k)
        if not eff[k]:
            print(f"  NOTE: {rname[k]} has too few repeat finishers for year effects; unadjusted.", file=sys.stderr)
            del eff[k]
    wxd = race_highs([e for e in tevs if e["year"] in years], wx, a.refresh)
    years = [yr for yr in years if yr in wxd]
    starts, n_none = build_starts(rows, refs, eff, years, a.max_gap)

    # every reference in the first one's time scale, then combined
    keys = list(refs); k0 = keys[0]; ratio = {k0: 1.0}
    for k in keys[1:]:
        both = [s[f"{k}_h"] / s[f"{k0}_h"] for s in starts if s[f"{k}_h"] and s[f"{k0}_h"]]
        if len(both) < 10:
            sys.exit(f"Only {len(both)} starts have both {rname[k0]} and {rname[k]} times; too few to put "
                     "them on one scale. Reorder or drop references.")
        ratio[k] = float(np.median(both))
    for s in starts:
        for k in keys[1:]:
            s[f"{k}_eq_h"] = s[f"{k}_h"] / ratio[k] if s[f"{k}_h"] else None
        s["x_h"] = combine(*(s[f"{k}_h"] / ratio[k] if s[f"{k}_h"] else None for k in keys))
    n_noage = sum(s["age"] <= 0 for s in starts)
    starts = [s for s in starts if s["age"] > 0]
    for s in starts: s["race_high_f"] = wxd[s["year"]][1]
    if len(starts) < 50 or sum(s["dnf"] for s in starts) < 10:
        print(f"  WARNING: only {len(starts)} starts / {sum(s['dnf'] for s in starts)} DNFs; the fit will be "
              "very uncertain.", file=sys.stderr)

    t = np.array([s["x_h"] for s in starts]); y = np.array([s["dnf"] for s in starts])
    pids = np.array([s["pid"] for s in starts]); yrs = np.array([s["year"] for s in starts])
    temp = np.array([s["race_high_f"] for s in starts]); age = np.array([s["age"] for s in starts], float)
    # covariates shift the intercept, per 10 units, centred on the average race day and median starter
    t_ref, a_ref = float(np.mean([wxd[v][1] for v in years])), float(np.median(age))
    Z = np.column_stack([(temp - t_ref) / 10, (age - a_ref) / 10])
    T0 = a.temp if a.temp is not None else t_ref
    A0 = my_age if my_age is not None else a_ref
    z_at = lambda T: np.array([(T - t_ref) / 10, (A0 - a_ref) / 10])
    ref_h = float(np.median(t))
    MODELS, knot, pw = make_models(ref_h, *np.percentile(t, [10, 95]))  # enough starts on each side of the knot
    unit = f"{rname[k0]}-equivalent"

    for k in sorted(eff):
        print(f"\n=== {rname[k]} year effects (same-runner fixed effects, vs average year) ===")
        for yr, (e, se, n) in sorted(eff[k].items()):
            print(f"  {yr}: {100*(math.exp(e)-1):+5.1f}% (95% CI +/-{196*se:.1f}%)  repeat finishers={n}")
        # A linear trend is indistinguishable from repeat runners ageing (or course changes)
        slope = 100 * np.polyfit(sorted(eff[k]), [e for _, (e, _, _) in sorted(eff[k].items())], 1)[0]
        if abs(slope) >= 1:
            print(f"  WARNING: trend {slope:+.1f}%/yr, likely ageing of repeat runners or course changes rather "
                  f"than conditions; consider leaving {k} out of --adjust.")

    print(f"\n=== {tname} starts used ===\n  years: {years}")
    print(f"  starts={len(y)}  DNFs={y.sum()}  runners={len(set(pids))}; dropped {n_none} with no reference "
          f"time within {a.max_gap:g} yr" + (f", {n_noage} with unknown age" if n_noage else ""))
    for k in keys:
        print(f"  {rname[k]}: {sum(1 for s in starts if s[f'{k}_h']):4d} starts"
              + (f", {rname[k]} / {rname[k0]} for the same runners = {ratio[k]:.3f}" if k != k0 else " (time scale)")
              + (", year-adjusted" if k in eff else ""))
    elevs = sorted({round(v[3] * 3.281, -1) for v in wxd.values()})
    pts_wx = sorted({v[2] for v in wxd.values()})
    wx_label = wx[2] if wx else ("course pin" + ("s" if len(pts_wx) > 1 else ""))
    elev = "/".join(f"{e:,.0f}" for e in elevs) + " ft"
    print(f"\n=== Race-day high at {wx_label} {'; '.join(f'{p[0]:.3f}, {p[1]:.3f}' for p in pts_wx)}, "
          f"{elev} (ERA5-Land) ===")
    for yr in years:
        m = yrs == yr
        print(f"  {yr} {wxd[yr][0]}  high {wxd[yr][1]:4.1f}F  starts={m.sum():3d}  DNF rate={y[m].mean():.2f}")
    print(f"  average race day {t_ref:.1f}F; median starter age {a_ref:.0f}")
    if len(years) < 6:
        print(f"  NOTE: only {len(years)} years; the temperature effect and year bootstrap are weakly identified.")

    print("\n=== Model comparison (MLE; every shape also has race-day high and age terms) ===")
    fits = {}
    for name, m in MODELS.items():
        th, fv = fit(m, t, y, Z)
        fits[name] = dict(th=th, k=m[0] + 2, aic=2 * fv + 2 * (m[0] + 2), cv=loyo(m, t, y, yrs, Z))
    cmax = max(v["cv"] for v in fits.values())
    for name, v in sorted(fits.items(), key=lambda kv: -kv[1]["cv"]):
        print(f"  {name:32s} k={v['k']}  held-out-year LL={v['cv']:8.2f} (d={v['cv']-cmax:5.2f})  AIC={v['aic']:.1f}")
    best = max(fits, key=lambda n: fits[n]["cv"])      # all candidates are monotone, so no parsimony margin
    M = MODELS[best]; th = fits[best]["th"]; f = M[1]; k = M[0]
    print(f"\n  Selected: {best}  (best held-out-year log-likelihood)")
    print(f"  {describe(best, th[:k], ref_h, knot, pw)}    (t = {unit} time; at {t_ref:.0f}F, age {a_ref:.0f})")

    # your equivalent time
    mine, notes, parts = None, [], []
    for spec in my:
        key, val = spec.split("=", 1)
        if key not in refs: sys.exit(f"--my {spec}: unknown reference key {key!r}")
        tstr, _, yr = val.partition("@")
        h = parse_hm(tstr); e = 0.0
        if key in eff:
            if yr and int(yr) in eff[key]: e = eff[key][int(yr)][0]
            else: notes.append(f"no {rname[key]} year effect for {yr or '(no year given)'}; your time is unadjusted")
        eq = h / math.exp(e) / ratio[key]
        parts.append((key, tstr, yr, e, eq))
    if parts: mine = combine(*(p[4] for p in parts))

    rng = np.random.default_rng(a.seed)
    lo_x, hi_x = np.percentile(t, [2.5, 97.5])
    step = min((v for v in (5, 10, 15, 30, 60, 120) if (hi_x - lo_x) * 60 / v <= 24), default=240) / 60
    grid = np.arange(math.floor(lo_x / step) * step, hi_x + step, step)
    pts = np.concatenate([grid, [mine]]) if mine else grid
    B_th = boot(M, t, y, pids, yrs, a.boot, rng, Z)
    lo_th, hi_th = np.percentile(B_th, [2.5, 97.5], axis=0)
    print("  parameter 95% CIs (runner x year bootstrap): " +
          ", ".join(f"theta{i}={th[i]:.3f} [{lo_th[i]:.3f}, {hi_th[i]:.3f}]" for i in range(k)))
    if best == "logistic, hinge time":
        print(f"  knot = {hm(knot(th[2]))} [95% CI {hm(knot(lo_th[2]))}-{hm(knot(hi_th[2]))}]"
              f" (allowed {hm(knot(-50))}-{hm(knot(50))})")
    elif best == "logistic, power time":
        print(f"  exponent = {pw(th[2]):.2f} [95% CI {pw(lo_th[2]):.2f}-{pw(hi_th[2]):.2f}]")
    for j, (lab, u) in enumerate((("race-day high", "+10F"), ("age", "+10 yr"))):
        print(f"  {lab}: OR per {u} = {np.exp(th[k + j]):.2f} "
              f"[95% CI {np.exp(lo_th[k + j]):.2f}-{np.exp(hi_th[k + j]):.2f}]")

    th0 = shift(M, th, z_at(T0)); B0 = np.array([shift(M, b, z_at(T0)) for b in B_th])
    B_p = np.array([f(bt, pts) for bt in B0])
    est = f(th0, pts); lo, hi = np.percentile(B_p, [2.5, 97.5], axis=0)
    print(f"\n=== P(DNF at {tname}) vs {unit} time ({best}; race-day high {T0:.0f}F, age {A0:.0f}) ===")
    print("  equiv   P(DNF)  95% CI         1 DNF per N starts (95% CI)")
    for i, g in enumerate(pts):
        tag = "  <- you" if i >= len(grid) else ""
        print(f"  {hm(g):>7}  {est[i]:5.1%}  [{lo[i]:5.1%}-{hi[i]:5.1%}]   "
              f"{1/est[i]:5.1f} ({1/hi[i]:.1f}-{1/lo[i]:.1f}){tag}")
    if parts:
        print("\n  You: " + "; ".join(
            f"{rname[key]} {tstr}" + (f" ({yr}, {100*(math.exp(e)-1):+.1f}% year effect)" if e else "")
            + (f" -> {hm(eq)} equivalent" if key != k0 or e else "") for key, tstr, yr, e, eq in parts)
            + f" -> combined {hm(mine)}")
        for n in notes: print(f"  NOTE: {n}")

    lo_T, hi_T = round(min(temp)), round(max(temp)); mid_T = round((lo_T + hi_T) / 2)
    if mine:
        print(f"\n=== By race-day high (age {A0:.0f}) ===")
        for T in sorted({lo_T, mid_T, hi_T, *range(5 * math.ceil(lo_T / 5), hi_T + 1, 5)}):
            th_g = shift(M, th, z_at(T)); B_g = np.array([shift(M, b, z_at(T)) for b in B_th])
            print(f"  {T}F: {describe(best, th_g, ref_h, knot, pw)}\n    your {hm(mine)}: {p_ci(f, th_g, B_g, mine)}")
        pm = np.concatenate([[f(shift(M, b, z_at(wxd[v][1])), mine) for b in B_th] for v in years])
        p_lo, p_med, p_hi = np.percentile(pm, [2.5, 50, 97.5])
        print(f"  race-day high unknown (bootstrap pooled over the {len(years)} observed race days): your {hm(mine)}: "
              f"median {p_med:.1%} [{p_lo:.1%}-{p_hi:.1%}], mean {pm.mean():.1%}")

    # outputs
    out = a.out or os.path.join("dnf_model_out", slug(tname))
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "starts.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["name"] + [c for c in starts[0] if c != "name"]); w.writeheader()
        w.writerows({c: round(v, 4) if isinstance(v, float) else v for c, v in s.items()} for s in starts)
    with open(os.path.join(out, "predictions.csv"), "w") as fh:
        fh.write("equiv_time,p_dnf,lo95,hi95\n")
        for g, e, l, h in zip(grid, est, lo, hi):
            fh.write(f"{hm(g)},{e:.4f},{l:.4f},{h:.4f}\n")
    try:
        temps = list(range(10 * math.ceil(lo_T / 10), hi_T + 1, 10))
        if len(temps) != 3: temps = [lo_T, round(t_ref), hi_T]
        xl = f"{short(rname[k0])}-equivalent time" + (", year-adjusted" if k0 in eff else "")
        yl = f"Probability of DNFing at {short(tname)}"
        plot_curves(os.path.join(out, "curve.png"), [(f"race-day high {T0:.0f}°F, age {A0:.0f}", "C0", t, y, B0)],
                    f, xl + " (h)", yl)
        plot_temp_family(os.path.join(out, "curve_by_temp.png"), temps, t, y, temp, [wxd[v][1] for v in years],
                         lambda T: np.array([shift(M, b, z_at(T)) for b in B_th]), f, xl,
                         yl + " (%)", f"Race-day high at {wx_label}, {elev}; age {A0:.0f}", mine)
        print(f"\nWrote {out}/: starts.csv, predictions.csv, curve.png, curve_by_temp.png")
    except ImportError:
        print(f"\nWrote {out}/: starts.csv, predictions.csv (install matplotlib for plots)")


if __name__ == "__main__":
    main()
