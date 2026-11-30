#!/usr/bin/env python3
"""
Manitou's Revenge DNF risk from a runner's Cat's Tail Trail Marathon and Breakneck Point 42K
times, race-day temperature and age.

Pipeline
  1. Discover every year's UltraSignup `did` for the three races from the event pages,
     then download each year's results JSON (cached in ./cache).
  2. Resolve identities: normalized name + a small alias table, split by
     birth-year consistency (race year - age, tolerance +/-2) so same-name
     different-age people are not merged.
  3. Estimate each race's year difficulty ("weather") with a two-way fixed-effects model
     on log finish time using runners who ran it >= 2 years. Breakneck times are always
     adjusted to an average year (its year effects have an SD of ~3%); Cat's Tail only with
     --adjust-ct (~2%, barely changes the fit).
  4. For each Manitou's start (finish or DNF; DNS dropped) in years where DNFs were
     recorded, attach the runner's Cat's Tail time nearest in race-year (ties go to the
     preceding fall) and Breakneck time nearest in days (ties go to the earlier race),
     each only if within --max-gap years: a stale time is a poor fitness proxy and
     flattens the fitted curve. The two measure the same fitness (log times correlate
     0.84; Breakneck adds nothing once Cat's Tail is known), so they are combined into one
     Cat's Tail-equivalent time: Breakneck divided by the same-runner Breakneck/Cat's Tail
     ratio, and the geometric mean when a runner has both.
  5. Fit candidate shapes that can't bend back up for fast runners (linear, hinge,
     power), select the best leave-one-Manitou's-year-out log-likelihood (the use case
     is predicting a new year; AIC ignores that starts cluster by year), and report
     coefficients, P(DNF), 1/P(DNF) with two-way (runner x Manitou's year) bootstrap CIs.
  6. Every model also carries two covariates that shift its intercept: the race-day high
     (ERA5-Land reanalysis via Open-Meteo) and the runner's age. Predictions are for a
     chosen race-day high (--temp, default the average race day) and age (--my-age).

Usage
  python3 manitou_dnf_model.py                      # full run, prints report
  python3 manitou_dnf_model.py --my-time 7:41
  python3 manitou_dnf_model.py --my-time 7:41 --temp 80      # race-week forecast
  python3 manitou_dnf_model.py --my-time 7:41 --my-bp none   # Cat's Tail only
  python3 manitou_dnf_model.py --adjust-ct --my-time 7:41 --my-year 2026
  python3 manitou_dnf_model.py --adjust-ct --my-time 7:41 --my-year-effect 2.5   # if your
                                                    # year's results aren't posted yet (+% slower)
Requires: numpy, scipy. Optional: matplotlib (for curve*.png).
"""
import argparse, csv, json, math, os, re, sys, time, unicodedata, urllib.request
from collections import Counter, defaultdict
from datetime import datetime

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

BASE = "https://ultrasignup.com"
# Seed result pages. Each page lists every year of that event series.
# Manitou's moved to a new UltraSignup event in 2023, so it needs two seeds.
# Breakneck Point: the 42K series only.
SEEDS = {"ct": [111250], "mr": [110936, 82239], "bp": [128950]}
# Same person, different spelling across years (verified by birth year).
ALIASES = {"sebastien|roder": "sebastian|roder",
           "lee|willet": "lee|willett",
           "nichole|ellis": "nicole|ellis"}
FINISH, DNF, DNS = 1, 2, 3
CACHE = "cache"
# Race-day weather point: Elka Park, just north of the Devil's Path section of the course.
# Pinned to ERA5-Land (0.1 deg grid) because Open-Meteo's default blend switches models in
# 2017, so years wouldn't be comparable.
WX_LAT, WX_LON, WX_NAME = 42.15, -74.15, "Elka Park"


# ----------------------------------------------------------------------------- fetch
def get(url, path, refresh=False):
    if not refresh and os.path.exists(path) and os.path.getsize(path) > 0:
        cached = open(path, encoding="utf-8").read()
        if cached.strip() != "[]":                         # empty = results not posted yet; retry
            return cached
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (research script)"})
    for attempt in range(4):
        try:
            txt = urllib.request.urlopen(req, timeout=30).read().decode("utf-8", "replace")
            open(path, "w", encoding="utf-8").write(txt)
            time.sleep(0.5)                                 # be polite
            return txt
        except Exception as e:
            if attempt == 3:
                raise
            time.sleep(2 * (attempt + 1))


def discover_dids(race, refresh):
    dids = {}
    for seed in SEEDS[race]:
        html = get(f"{BASE}/results_event.aspx?did={seed}",
                   f"{CACHE}/{race}_event_{seed}.html", refresh)
        for did, yr in re.findall(r"results_event\.aspx\?did=(\d+)'\s*>\s*(\d{4})\s*<", html):
            dids[int(yr)] = int(did)
    if not dids:
        sys.exit(f"Could not discover years for {race}; UltraSignup page layout may have changed.")
    return dids


def load_results(refresh):
    rows = []
    for race in ("ct", "mr", "bp"):
        for yr, did in sorted(discover_dids(race, refresh).items()):
            txt = get(f"{BASE}/service/events.svc/results/{did}/1/json",
                      f"{CACHE}/{race}{yr}.json", refresh)
            data = json.loads(txt)
            for r in data:
                rows.append(dict(race=race, year=yr, first=r.get("firstname") or "",
                                 last=r.get("lastname") or "", age=r.get("age") or 0,
                                 status=r.get("status"), secs=int(r.get("time") or 0) / 1000))
            print(f"  {race.upper()} {yr} did={did}: {len(data)} rows", file=sys.stderr)
    return rows


def race_dates(race, years, refresh):
    """{year: race date} from each year's UltraSignup event page."""
    dids = discover_dids(race, False)
    out = {}
    for yr in years:
        html = get(f"{BASE}/results_event.aspx?did={dids[yr]}", f"{CACHE}/{race}_event_{dids[yr]}.html", refresh)
        out[yr] = datetime.strptime(re.search(r'"start":"(\w+ \d{1,2}, \d{4})', html).group(1), "%B %d, %Y").date()
    return out


def race_weather(years, refresh):
    """({year: (race date, race-day high in F)}, elevation in m the values refer to) for Manitou's."""
    wx = {}
    for yr, d in race_dates("mr", years, refresh).items():
        url = (f"https://archive-api.open-meteo.com/v1/archive?latitude={WX_LAT}&longitude={WX_LON}"
               f"&start_date={d}&end_date={d}&daily=temperature_2m_max&temperature_unit=fahrenheit"
               "&timezone=America%2FNew_York&models=era5_land")
        j = json.loads(get(url, f"{CACHE}/wx_era5land_tmax_mr{yr}.json", refresh))
        wx[yr] = (d, j["daily"]["temperature_2m_max"][0])
    return wx, j["elevation"]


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
    return {yr: (float(e), float(s), Counter(r["year"] for r in R)[yr]) for yr, e, s in zip(years, eff, se)}


# --------------------------------------------------------------------- build starts
def build_starts(rows, ct_eff, bp_eff, max_gap, refresh):
    """Manitou's starts with the runner's Cat's Tail and Breakneck times in hours, each None if
    the runner has none within max_gap years. Breakneck times are adjusted by bp_eff; Cat's Tail
    times by ct_eff if given. Returns starts, DNF-recording years, starts with neither time."""
    mr_dnf_years = sorted({r["year"] for r in rows if r["race"] == "mr" and r["status"] == DNF})
    mdate = race_dates("mr", mr_dnf_years, refresh)
    bdate = race_dates("bp", sorted(bp_eff), refresh)
    ct, bp, ms = defaultdict(list), defaultdict(list), []
    for r in rows:
        fin = r["status"] == FINISH and r["secs"] > 0
        if r["race"] == "ct" and fin and (ct_eff is None or r["year"] in ct_eff):
            ct[r["pid"]].append(r)
        elif r["race"] == "bp" and fin and r["year"] in bp_eff:
            bp[r["pid"]].append(r)
        elif r["race"] == "mr" and r["status"] in (FINISH, DNF) and r["year"] in mr_dnf_years:
            ms.append(r)
    starts, n_none = [], 0
    for m in ms:
        s = dict(pid=m["pid"], name=m["name"], mr_year=m["year"], dnf=int(m["status"] == DNF), age=m["age"],
                 ct_year=None, ct_h=None, bp_year=None, bp_raw_h=None, bp_adj_h=None)
        c = min(ct[m["pid"]], key=lambda c: (abs(c["year"] - (m["year"] - 0.5)), c["year"]), default=None)
        if c and abs(c["year"] - (m["year"] - 0.5)) <= max_gap:
            s.update(ct_year=c["year"], ct_h=c["secs"] / 3600 / math.exp(ct_eff[c["year"]][0] if ct_eff else 0.0))
        days = lambda b: (bdate[b["year"]] - mdate[m["year"]]).days
        b = min(bp[m["pid"]], key=lambda b: (abs(days(b)), days(b)), default=None)
        if b and abs(days(b)) <= 365 * max_gap:
            s.update(bp_year=b["year"], bp_raw_h=b["secs"] / 3600,
                     bp_adj_h=b["secs"] / 3600 / math.exp(bp_eff[b["year"]][0]))
        if s["ct_h"] is None and s["bp_adj_h"] is None:
            n_none += 1; continue
        starts.append(s)
    return starts, mr_dnf_years, n_none


def combine(*hours):
    """Cat's Tail-equivalent time: the geometric mean of whichever times are present."""
    v = [h for h in hours if h is not None]
    return math.exp(sum(map(math.log, v)) / len(v)) if v else None


# ---------------------------------------------------------------------------- models
REF = 7 + 41 / 60             # centre covariates at 7:41 so intercepts are interpretable


def _lin(t): return t - REF
def _knot(u): return 5.5 + 3.0 * expit(u)          # hinge knot, kept within 5:30-8:30 so it can't wander
def _pow(u): return 0.1 + 14.9 * expit(u)          # power exponent, kept within 0.1-15


# Candidate shapes can't bend back up for fast runners. Quadratic-log, spline and floor forms
# fit held-out years about as well but turned up at fast times (quadratic, spline) or became
# step functions (floor) in most or many bootstrap resamples.
MODELS = {  # name: (k, predictor(theta, t) -> p, starting points)
    "logistic, linear time": (2, lambda th, t: expit(th[0] + th[1] * _lin(t)), [[-1.3, .7]]),
    "logistic, hinge time":  (3, lambda th, t: expit(th[0] + th[1] * np.maximum(0.0, t - _knot(th[2]))),
                              [[-2.5, 1.2, 0.0], [-2.5, 1.0, -1.0], [-2.5, 1.5, 1.0]]),
    "logistic, power time":  (3, lambda th, t: expit(th[0] + th[1] * ((t / REF) ** _pow(th[2]) - 1) / _pow(th[2])),
                              [[-1.3, 5.5, -2.74], [-1.3, 5.5, -1.04], [-1.3, 5.5, 0.08]]),
}


def nll(th, f, t, y):
    p = np.clip(f(th, t), 1e-12, 1 - 1e-12)
    return -np.sum(y * np.log(p) + (1 - y) * np.log(1 - p))


def fit(name, t, y, Z=None):
    """MLE of the named model. With covariates Z (n x q), theta gains q entries after the
    model's own k that shift its intercept by Z @ theta[k:] (see shift)."""
    k, f0, x0s = MODELS[name]
    f = f0 if Z is None else (lambda th, t: f0([th[0] + Z @ th[k:]] + list(th[1:k]), t))
    if Z is not None: x0s = [list(x0) + [0.0] * Z.shape[1] for x0 in x0s]
    best = min((minimize(nll, x0, args=(f, t, y), method="Nelder-Mead",
                         options={"maxiter": 20000, "xatol": 1e-8, "fatol": 1e-10}) for x0 in x0s),
               key=lambda r: r.fun)
    return best.x, best.fun


def shift(name, th, z):
    """Parameters of a covariate fit, as a plain model at covariate values z."""
    k = MODELS[name][0]
    return np.r_[th[0] + np.dot(z, th[k:]), th[1:k]]


def boot(name, t, y, pids, yrs, n, rng, Z=None):
    """Two-way pigeonhole bootstrap (slightly conservative): starts share both runner
    traits and race-day conditions, so resample runners and Manitou's years
    independently and weight each start by the product of the two draw counts."""
    upid, pinv = np.unique(pids, return_inverse=True)
    uyr, yinv = np.unique(yrs, return_inverse=True)
    B = []
    for _ in range(n):
        w = (np.bincount(rng.integers(len(upid), size=len(upid)), minlength=len(upid))[pinv] *
             np.bincount(rng.integers(len(uyr), size=len(uyr)), minlength=len(uyr))[yinv])
        ii = np.repeat(np.arange(len(y)), w)
        B.append(fit(name, t[ii], y[ii], None if Z is None else Z[ii])[0])
    return np.array(B)


def loyo(name, t, y, yrs, Z):
    """Leave-one-Manitou's-year-out log-likelihood of the named model with covariates Z."""
    k, f0, _ = MODELS[name]; tot = 0.0
    for v in np.unique(yrs):
        tr, te = yrs != v, yrs == v
        th, _ = fit(name, t[tr], y[tr], Z[tr])
        p = np.clip(f0([th[0] + Z[te] @ th[k:]] + list(th[1:k]), t[te]), 1e-12, 1 - 1e-12)
        tot += np.sum(y[te] * np.log(p) + (1 - y[te]) * np.log(1 - p))
    return tot


def p_ci(f, th, B, x):
    lo, hi = np.percentile([f(b, x) for b in B], [2.5, 97.5])
    return f"P(DNF)={f(th, x):.1%} [{lo:.1%}-{hi:.1%}]"


def plot_curves(path, curves, f, xlabel, title=None):
    """curves: [(label, color, t, y, B_th)]; each gets its bootstrap median, 95% band and jittered starts."""
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    pct = r"\%" if plt.rcParams["text.usetex"] else "%"
    fig, ax = plt.subplots(figsize=(4.5, 4.5)); ax.set_box_aspect(1)
    jrng = np.random.default_rng(1)
    for label, color, t, y, B in curves:
        fine = np.linspace(t.min(), t.max(), 200)
        flo, fmed, fhi = np.percentile([f(b, fine) for b in B], [2.5, 50, 97.5], axis=0)
        ax.fill_between(fine, flo, fhi, facecolor=color, edgecolor=color, alpha=.3, lw=1, label=label)
        ax.plot(fine, fmed, color=color, lw=2)
        ax.scatter(t, y + (jrng.random(len(y)) - .5) * .04, s=8, alpha=.35, color=color)
    ax.set_xlabel(xlabel); ax.set_ylabel("Probability of DNFing at Manitou's Revenge"); ax.set_ylim(-.05, 1.05)
    ax.legend(loc="center left", title=f"95{pct} bootstrap interval" + (f"\n{title}" if title else ""))
    fig.tight_layout(); fig.savefig(path, dpi=200); plt.close(fig)


def hm(h): m = int(round(h * 60)); return f"{m//60}:{m%60:02d}"


def parse_hm(s):
    """h:mm or h:mm:ss -> hours; None for an empty or 'none' argument."""
    if not s or s.lower() == "none": return None
    p = [int(v) for v in s.split(":")]
    return p[0] + p[1] / 60 + (p[2] / 3600 if len(p) > 2 else 0)


def describe(name, th):
    if name == "logistic, linear time":
        return f"logit P = {th[0]:.3f} + {th[1]:.3f}*(t - 7.683 h)    [OR per 30 min = {math.exp(th[1]/2):.2f}]"
    if name == "logistic, hinge time":
        return (f"logit P = {th[0]:.3f} + {th[1]:.3f}*max(0, t - {hm(_knot(th[2]))})    [P = {expit(th[0]):.1%} "
                f"up to the knot; OR per 30 min after it = {math.exp(th[1]/2):.2f}]")
    return f"logit P = {th[0]:.3f} + {th[1]:.3f}*((t/7:41)^p - 1)/p,  p = {_pow(th[2]):.2f}"


# ------------------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true", help="re-download everything")
    ap.add_argument("--my-time", default="7:41", help="your Cat's Tail time h:mm ('none' if you have none)")
    ap.add_argument("--my-bp", default="8:11:49", help="your Breakneck Point 42K time h:mm[:ss] ('none' if none)")
    ap.add_argument("--my-bp-year", type=int, default=2026, help="year of your Breakneck time")
    ap.add_argument("--adjust-ct", action="store_true",
                    help="adjust Cat's Tail times for year-to-year conditions")
    ap.add_argument("--my-year", type=int, default=None, help="year you ran Cat's Tail (with --adjust-ct)")
    ap.add_argument("--my-year-effect", type=float, default=None,
                    help="%% slower than an average year, if your year isn't in the data yet (with --adjust-ct)")
    ap.add_argument("--max-gap", type=float, default=2,
                    help="max years between a Manitou's start and a Cat's Tail or Breakneck time used for it")
    ap.add_argument("--temp", type=float, default=None,
                    help="race-day high (F, at the weather point) to predict for; default: the average race day")
    ap.add_argument("--my-age", type=float, default=34, help="your age on race day")
    ap.add_argument("--boot", type=int, default=2000, help="runner x year bootstrap reps")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(CACHE, exist_ok=True)

    print("Fetching results...", file=sys.stderr)
    rows = resolve_people(load_results(a.refresh))
    yeff = year_effects(rows, "ct") if a.adjust_ct else None
    bp_eff = year_effects(rows, "bp")
    starts, dny, n_none = build_starts(rows, yeff, bp_eff, a.max_gap, a.refresh)
    k_bp = float(np.median([s["bp_adj_h"] / s["ct_h"] for s in starts if s["ct_h"] and s["bp_adj_h"]]))
    for s in starts:                                    # Breakneck in Cat's Tail terms, then combined
        s["bp_ct_h"] = s["bp_adj_h"] / k_bp if s["bp_adj_h"] else None
        s["x_h"] = combine(s["ct_h"], s["bp_ct_h"])
    n_noage = sum(s["age"] <= 0 for s in starts)
    starts = [s for s in starts if s["age"] > 0]
    wx, gelev = race_weather(dny, a.refresh)
    for s in starts: s["race_high_f"] = wx[s["mr_year"]][1]
    t = np.array([s["x_h"] for s in starts]); y = np.array([s["dnf"] for s in starts])
    pids = np.array([s["pid"] for s in starts]); yrs = np.array([s["mr_year"] for s in starts])
    temp = np.array([s["race_high_f"] for s in starts]); age = np.array([s["age"] for s in starts], float)
    # covariates shift the intercept, per 10 units, centred on the average race day and median starter
    t_ref, a_ref = float(np.mean([wx[v][1] for v in dny])), float(np.median(age))
    Z = np.column_stack([(temp - t_ref) / 10, (age - a_ref) / 10])
    T0 = a.temp if a.temp is not None else t_ref
    A0 = a.my_age
    z_at = lambda T: np.array([(T - t_ref) / 10, (A0 - a_ref) / 10])

    if yeff is not None:
        print("\n=== Cat's Tail year effects (same-runner fixed effects, vs average year) ===")
        for yr, (e, se, n) in sorted(yeff.items()):
            print(f"  {yr}: {100*(math.exp(e)-1):+5.1f}% (95% CI +/-{196*se:.1f}%)  repeat finishers={n}")

    print(f"\n=== Manitou's starts used ===\n  DNF-recording years: {dny}")
    print(f"  starts={len(y)}  DNFs={y.sum()}  runners={len(set(pids))}")
    n_ct = sum(1 for s in starts if s["ct_h"] and not s["bp_ct_h"]); n_bp = sum(1 for s in starts if s["bp_ct_h"] and not s["ct_h"])
    print(f"  Cat's Tail only {n_ct}, Breakneck only {n_bp}, both {len(starts) - n_ct - n_bp}; dropped {n_none} "
          f"with neither within {a.max_gap:g} yr" + (f", {n_noage} with unknown age" if n_noage else ""))
    print(f"  Breakneck / Cat's Tail for the same runners = {k_bp:.3f}; Breakneck year effects: "
          + "  ".join(f"{v}:{100*(math.exp(e)-1):+.0f}%" for v, (e, _, _) in sorted(bp_eff.items())))
    elev = f"{round(gelev * 3.281, -1):,.0f} ft"
    print(f"\n=== Race-day high at {WX_NAME}, {elev} (ERA5-Land) ===")
    for yr in dny:
        m = yrs == yr
        print(f"  {yr} {wx[yr][0]}  high {wx[yr][1]:4.1f}F  starts={m.sum():3d}  DNF rate={y[m].mean():.2f}")
    print(f"  average race day {t_ref:.1f}F; median starter age {a_ref:.0f}")

    print("\n=== Model comparison (MLE; every shape also has race-day high and age terms) ===")
    fits = {}
    for name, (k, _, _) in MODELS.items():
        th, f = fit(name, t, y, Z)
        fits[name] = dict(th=th, k=k + 2, aic=2 * f + 2 * (k + 2), cv=loyo(name, t, y, yrs, Z))
    cmax = max(v["cv"] for v in fits.values())
    for name, v in sorted(fits.items(), key=lambda kv: -kv[1]["cv"]):
        print(f"  {name:32s} k={v['k']}  held-out-year LL={v['cv']:8.2f} (d={v['cv']-cmax:5.2f})  AIC={v['aic']:.1f}")
    best = max(fits, key=lambda n: fits[n]["cv"])      # all candidates are monotone, so no parsimony margin
    print(f"\n  Selected: {best}  (best held-out-year log-likelihood)")
    th = fits[best]["th"]; f = MODELS[best][1]; k = MODELS[best][0]
    print(f"  {describe(best, th[:k])}    (at {t_ref:.0f}F, age {a_ref:.0f})")

    rng = np.random.default_rng(a.seed)
    grid = np.arange(5.0, 9.51, 0.25)
    eff_pct = 0.0
    if yeff is not None and a.my_year_effect is not None: eff_pct = a.my_year_effect
    elif yeff is not None and a.my_year in yeff: eff_pct = 100 * (math.exp(yeff[a.my_year][0]) - 1)
    my_ct = parse_hm(a.my_time); my_bp = parse_hm(a.my_bp)
    my_ct = my_ct / (1 + eff_pct / 100) if my_ct is not None else None
    my_bp_ct = my_bp / math.exp(bp_eff.get(a.my_bp_year, (0.0,))[0]) / k_bp if my_bp is not None else None
    mine = combine(my_ct, my_bp_ct)
    if mine is None: sys.exit("Give --my-time and/or --my-bp.")
    pts = np.concatenate([grid, [mine]])
    B_th = boot(best, t, y, pids, yrs, a.boot, rng, Z)
    lo_th, hi_th = np.percentile(B_th, [2.5, 97.5], axis=0)
    print("  parameter 95% CIs (runner x year bootstrap): " +
          ", ".join(f"theta{i}={th[i]:.3f} [{lo_th[i]:.3f}, {hi_th[i]:.3f}]" for i in range(k)))
    if best == "logistic, hinge time":
        print(f"  knot = {hm(_knot(th[2]))} [95% CI {hm(_knot(lo_th[2]))}-{hm(_knot(hi_th[2]))}]")
    elif best == "logistic, power time":
        print(f"  exponent = {_pow(th[2]):.2f} [95% CI {_pow(lo_th[2]):.2f}-{_pow(hi_th[2]):.2f}]")
    for j, (lab, unit) in enumerate((("race-day high", "+10F"), ("age", "+10 yr"))):
        print(f"  {lab}: OR per {unit} = {np.exp(th[k + j]):.2f} "
              f"[95% CI {np.exp(lo_th[k + j]):.2f}-{np.exp(hi_th[k + j]):.2f}]")

    th0 = shift(best, th, z_at(T0)); B0 = np.array([shift(best, b, z_at(T0)) for b in B_th])
    B_p = np.array([f(bt, pts) for bt in B0])
    est = f(th0, pts); lo, hi = np.percentile(B_p, [2.5, 97.5], axis=0)
    print(f"\n=== P(DNF at Manitou's) vs Cat's Tail-equivalent time ({best}; race-day high {T0:.0f}F, age {A0:.0f}) ===")
    print(" CT-equiv  P(DNF)  95% CI         1 DNF per N starts (95% CI)")
    for i, g in enumerate(pts):
        tag = "  <- you" if i >= len(grid) else ""
        print(f"  {hm(g):>7}  {est[i]:5.1%}  [{lo[i]:5.1%}-{hi[i]:5.1%}]   "
              f"{1/est[i]:5.1f} ({1/hi[i]:.1f}-{1/lo[i]:.1f}){tag}")
    print(f"\n  You: Cat's Tail {a.my_time}" + (f" ({eff_pct:+.1f}% year effect)" if yeff is not None else "")
          + f", Breakneck {a.my_bp}" + (f" ({a.my_bp_year}, {100*(math.exp(bp_eff[a.my_bp_year][0])-1):+.1f}% year "
          f"effect -> {hm(my_bp_ct)} Cat's Tail-equivalent)" if my_bp is not None and a.my_bp_year in bp_eff else "")
          + f" -> combined {hm(mine)}")
    if yeff is not None and a.my_year and a.my_year not in yeff and a.my_year_effect is None:
        print(f"  NOTE: {a.my_year} Cat's Tail results not in the data yet; no weather adjustment applied.")
    if my_bp is not None and a.my_bp_year not in bp_eff:
        print(f"  NOTE: no Breakneck year effect for {a.my_bp_year}; your Breakneck time is unadjusted.")

    # outputs
    with open("starts.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["name"] + [k for k in starts[0] if k != "name"]); w.writeheader()
        w.writerows({k: round(v, 4) if isinstance(v, float) else v for k, v in s.items()} for s in starts)
    with open("predictions.csv", "w") as fh:
        fh.write("ct_equiv_time,p_dnf,lo95,hi95\n")
        for g, e, l, h in zip(grid, est, lo, hi):
            fh.write(f"{hm(g)},{e:.4f},{l:.4f},{h:.4f}\n")

    def by_temp(temps, label):
        """Curves at the given race-day highs from the same fit; each shows the starts from the
        race days nearest its temperature."""
        near = np.argmin([np.abs(temp - T) for T, _ in temps], axis=0)
        return [(label(T), color, t[near == i], y[near == i], np.array([shift(best, b, z_at(T)) for b in B_th]))
                for i, (T, color) in enumerate(temps)]
    hot_cool = by_temp(((80, "C3"), (65, "C0")), lambda T: f"race-day high {T}$^\\circ$F\nat {WX_NAME}, {elev}\n")
    lo_T, hi_T = round(min(temp)), round(max(temp))                  # span the observed race days
    three = by_temp(((hi_T, "C3"), (round((lo_T + hi_T) / 2), "C4"), (lo_T, "C0")), lambda T: f"{T}$^\\circ$F")
    print(f"\n=== By race-day high (age {A0:.0f}) ===")
    for T in sorted({65, 80, lo_T, hi_T, round((lo_T + hi_T) / 2)}):
        th_g = shift(best, th, z_at(T)); B_g = np.array([shift(best, b, z_at(T)) for b in B_th])
        print(f"  {T}F: {describe(best, th_g)}\n    your {hm(mine)}: {p_ci(f, th_g, B_g, mine)}")

    try:
        xl = "Cat's Tail-equivalent time (h)"
        plot_curves("curve.png", [(f"race-day high {T0:.0f}$^\\circ$F, age {A0:.0f}", "C0", t, y, B0)], f, xl)
        plot_curves("curve_hot_cool.png", hot_cool, f, xl)
        plot_curves("curve_hot_cool_3temps.png", three, f, xl, f"race-day high at {WX_NAME}, {elev}")
        print("\nWrote starts.csv, predictions.csv, curve.png, curve_hot_cool.png, curve_hot_cool_3temps.png")
    except ImportError:
        print("\nWrote starts.csv, predictions.csv (install matplotlib for plots)")


if __name__ == "__main__":
    main()
