"""Fit Garmin's GAP curve from the GAP speed Enduro 3 FIT files record each
second (undocumented record field 140, mm/s), and print the table used in
gap_model.py / GapModel.mc.

    python fit_garmin_curve.py ../../runs/*.fit [--plot out.png]

Only steady-grade seconds are used (grade over the trailing 30, 80 and 150 m
agree within 1%), so the result doesn't depend on how Garmin estimates grade.
Per-1%-bin medians of GAP speed / speed are smoothed by a cubic spline weighted
by each bin's bootstrap-over-runs standard error (floored at 0.002), and
tabulated over G0..G1.

Above G1 there are too few steady seconds to bin, so the tail is fitted to whole
runs instead: Garmin's GAP distance over a run, the sum of field 140 x dt, must
equal sum(f(grade) x speed x dt) over its moving seconds. The tail is
f(G1) + TAIL_SLOPE x (min(grade, CAP) - G1); CAP is the cap that fit best, and
TAIL_SLOPE is fitted by least squares in relative error over the runs with steep
seconds. Steeper than CAP, Garmin appears to hold the grade at CAP.
"""

import argparse

import fitparse
import numpy as np
from scipy.interpolate import UnivariateSpline

STEADY_PCT = 1.0
MIN_SPEED = 1.5  # m/s; excludes walking and standing
MIN_SAMPLES, MIN_RUNS = 40, 5
SE_FLOOR = 0.002
G0, G1 = -24, 14  # table range, % grade
CAP = 25.0  # % grade; Garmin's factor stops rising past it
SMOOTH = 0.5  # the spline's sum of squared residuals in se, per bin


def load(path):
    recs = [r.get_values() for r in fitparse.FitFile(path).get_messages("record")]
    recs = [r for r in recs if r.get("distance") is not None and r.get("enhanced_altitude") is not None
            and r.get("enhanced_speed") is not None and r.get("unknown_140") is not None
            and r.get("timestamp") is not None]
    if len(recs) < 300:
        return None
    d = np.maximum.accumulate(np.array([r["distance"] for r in recs], float))
    a = np.array([r["enhanced_altitude"] for r in recs], float)
    v = np.array([r["enhanced_speed"] for r in recs], float)
    u = np.array([r["unknown_140"] for r in recs], float) / 1000
    t = np.array([r["timestamp"].timestamp() for r in recs])
    return d, a, v, u, np.clip(np.diff(t, prepend=t[0]), 0, 5)


def trailing_slope(d, a, length):
    """Least-squares slope (%) of a vs d over the trailing `length` meters."""
    c = lambda x: np.concatenate([[0], np.cumsum(x)])
    S1, Sd, Sa, Sdd, Sda = c(np.ones_like(d)), c(d), c(a), c(d * d), c(d * a)
    i0 = np.searchsorted(d, d - length, "left")
    i1 = np.arange(len(d)) + 1
    n, sd, sa = S1[i1] - S1[i0], Sd[i1] - Sd[i0], Sa[i1] - Sa[i0]
    sdd, sda = Sdd[i1] - Sdd[i0], Sda[i1] - Sda[i0]
    den = n * sdd - sd * sd
    with np.errstate(divide="ignore", invalid="ignore"):
        g = 100 * (n * sda - sd * sa) / den
    g[(n < 3) | (den <= 1e-6)] = np.nan
    return g


def steady_samples(runs):
    G, R, RUN = [], [], []
    for k, (d, a, v, u, _) in enumerate(runs):
        g30, g80, g150 = (trailing_slope(d, a, L) for L in (30, 80, 150))
        ok = ((v > MIN_SPEED) & (u > 0) & np.isfinite(g30) & np.isfinite(g80) & np.isfinite(g150)
              & (np.abs(g30 - g80) < STEADY_PCT) & (np.abs(g150 - g80) < STEADY_PCT))
        G.append(g80[ok])
        R.append(u[ok] / v[ok])
        RUN.append(np.full(ok.sum(), k))
    return np.concatenate(G), np.concatenate(R), np.concatenate(RUN), len(G)


def binned(G, R, RUN, rng):
    rows = []
    for c in np.arange(-25, 21, 1.0):
        m = np.abs(G - c) < 0.5
        ids = np.unique(RUN[m])
        if m.sum() < MIN_SAMPLES or len(ids) < MIN_RUNS:
            continue
        by = {i: R[m][RUN[m] == i] for i in ids}
        boot = [np.median(np.concatenate([by[i] for i in rng.choice(ids, len(ids))])) for _ in range(300)]
        rows.append((c, len(ids), np.median(R[m]), np.std(boot)))
    return np.array(rows)


def table(rows):
    """The bins smoothed by a cubic spline weighted by 1 / se. SMOOTH sets how far it may stray: at 0.5 each bin is
    within about 1.5 se, and each run's GAP distance is matched as closely as by the bins themselves."""
    c, _, med, se = rows.T
    spl = UnivariateSpline(c, med, w=1 / np.maximum(se, SE_FLOOR), k=3, s=SMOOTH * len(c))
    return spl


def tail_slope(runs, F):
    """The slope above G1 (per % grade, the grade held at CAP) that best matches each run's GAP distance, by least
    squares in relative error over the runs with seconds steeper than G1."""
    x, y, w = [], [], []
    for d, a, v, u, dt in runs:
        g = trailing_slope(d, a, 80)
        ok = np.isfinite(g) & (v > 0.5) & (u > 0)
        g, dist, gap = g[ok], (v * dt)[ok], (u * dt)[ok]
        steep = g > G1
        if steep.sum() < 60:
            continue
        below = np.sum(np.interp(np.maximum(g[~steep], G0), np.arange(G0, G1 + 1), F) * dist[~steep])
        x.append(np.sum((np.minimum(g[steep], CAP) - G1) * dist[steep]))
        y.append(gap.sum() - below - F[-1] * dist[steep].sum())
        w.append(1 / gap.sum() ** 2)
    x, y, w = map(np.array, (x, y, w))
    return float(np.sum(w * x * y) / np.sum(w * x * x)), len(x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("fits", nargs="+")
    ap.add_argument("--plot")
    args = ap.parse_args()

    runs = [x for x in map(load, args.fits) if x is not None]
    G, R, RUN, nruns = steady_samples(runs)
    rows = binned(G, R, RUN, np.random.default_rng(0))
    spl = table(rows)
    F = spl(np.arange(G0, G1 + 1.0))
    slope, n_steep = tail_slope(runs, F)

    print(f"{nruns} runs with field 140, {len(G)} steady-grade seconds")
    for row in rows:
        print("  %+4.0f%%  runs %3d  median %.3f  se %.4f  fit %.3f" % (*row, spl(row[0])))
    print(f"G0 = {float(G0)}")
    for i in range(0, len(F), 10):
        print("    " + ", ".join("%.4f" % x for x in F[i:i + 10]) + ",")
    print(f"TAIL_SLOPE = {slope:.4f}  # from {n_steep} runs with steep seconds; CAP = {CAP}")

    if args.plot:
        plot(args.plot, rows, F, slope)


def plot(path, rows, F, slope):
    import sys
    from pathlib import Path

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "gap_calculator"))
    from elevation_profile import _minetti_gap_factor, _strava_gap_factor

    grid = np.arange(G0, G1 + 1.0)

    def garmin(g):  # as gap_model.garmin
        out = np.interp(g, grid, F)
        lo, hi = g < grid[0], g > grid[-1]
        out[lo] = F[0] + (F[1] - F[0]) * (g[lo] - grid[0])
        out[hi] = F[-1] + slope * (np.minimum(g[hi], CAP) - grid[-1])
        return out

    c, runs, med, se = rows.T
    blue, orange, aqua, ink = "#2a78d6", "#eb6834", "#1baf7a", "#6b6a64"
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.axhline(1, color=ink, lw=0.6, alpha=0.5)
    ax.axvline(0, color=ink, lw=0.6, alpha=0.5)
    gx = np.linspace(-25, 30, 500)
    ax.plot(gx, _minetti_gap_factor(gx), color=aqua, lw=2, ls="--", label=r"Minetti et al.\ (2002)")
    ax.plot(gx, _strava_gap_factor(gx), color=orange, lw=2, label="Strava")
    gin = np.linspace(G0, G1, 300)
    ax.plot(gin, garmin(gin), color=blue, lw=2, label="Garmin fit (used in field)")
    for seg in (np.linspace(-25, G0, 10), np.linspace(G1, 30, 50)):
        ax.plot(seg, garmin(seg), color=blue, lw=2, ls=":")
    good = se / med <= 0.01
    ax.errorbar(c[good], med[good], yerr=se[good], fmt="o", ms=3.5, color=blue, mec="white", mew=0.6,
                elinewidth=1, capsize=0, label=r"Garmin bins, se $\le$ 1\%")
    ax.errorbar(c[~good], med[~good], yerr=se[~good], fmt="o", ms=3.5, mfc="white", color=blue, mew=1,
                elinewidth=1, capsize=0, label=r"Garmin bins, se $>$ 1\%")
    ax.set_xlim(-25, 30)
    ax.set_ylim(0.4, 3.2)
    ax.set_xlabel(r"Grade (\%)")
    ax.set_ylabel("GAP speed / actual speed")
    ax.legend(loc="upper left", fontsize=7.5)
    ax.text(29.5, 0.45, r"Garmin: steady-grade seconds;" "\n" r"error bars: bootstrap over runs. Dotted: past the bins",
            ha="right", va="bottom", fontsize=6.5, color=ink)
    fig.tight_layout()
    fig.savefig(path)


if __name__ == "__main__":
    main()
