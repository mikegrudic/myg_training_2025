"""Personalized grade-adjusted pace from heart rate.

    dHR/dt = (HR_eq - HR) / tau
    HR_eq  = h_run + k * P + d * W
    P      = v * f(grade),   f = 1 + a*x + b*x^2 uphill, 1 + a*x + c*x^2 downhill,
                             x = grade as a fraction
    dW/dt  = max(0, P - P_d) - W / tau_W

h_run is a per-run baseline. W is a slow stage: effort above P_d (which lands
near walking pace) leaking away with time constant tau_W, so HR keeps creeping
up for several minutes into a sustained effort and lingers after it.

Separate uphill and downhill curvature keep the climbs from setting the
descent factors, so the bootstrap band reflects how well descents are measured.

This form was chosen by cross-validation over runs against heavier ones (a
7-knot f, separate slow-stage and drift terms, separate rise and fall lags),
which predicted no better and had strongly correlated parameters.

Fit to road runs (sub_sport generic) from the last DAYS days. Reported
parameters come from a fit to all runs; N_FOLDS-fold cross-validation over runs
compares f against Garmin's and Strava's curves and no grade adjustment, each
with the other parameters refit; uncertainties come from bootstrapping runs.
Results are also reported in a less correlated set: steady-state HR at 10:00 and
8:00/mi GAP, the fraction of that rise on the fast timescale, and f(+-10%).

    python running_hr_gap_model.py [--runs-dir runs] [--key-run ID] [--robust] [--boot N]
        [--table t.dat] [--plot-curve c.png] [--plot-key k.png] [--plot-runs r.png]
        [--plot-pace-hr p.png]
"""

import argparse
import sys
from datetime import datetime, timedelta
from glob import glob
from pathlib import Path

import fitparse
import numpy as np
from numba import njit
from scipy.optimize import least_squares

sys.path.insert(0, "gap_datafield/reference")
sys.path.insert(0, "gap_calculator")
from gap_model import factor as garmin_factor  # noqa: E402
from elevation_profile import _minetti_gap_factor, _strava_gap_factor  # noqa: E402

DAYS = 91
MIN_MINUTES = 15
GRADE_HALF_M = 20.0
GAP_S = 30.0  # a timestamp gap longer than this restarts the HR state (smart recording leaves 3-15 s gaps)
STRIDE = 5  # fit every 5th second; HR is heavily autocorrelated anyway
N_FOLDS = 3
EXCLUDE = {"25064680906": "chest strap not recording; wrist HR has spurious spikes to ~160"}
KEY_RUN = "25042491620"  # default --key-run: 45 min at threshold in runs/
ROBUST_BPM = 4.0  # --robust: soft-L1 scale, so brief wrist-HR glitches don't steer the fit
GRADE_RANGE = (-12, 16)  # % grade with enough data to constrain f; the table covers this

GLOBALS = ["k", "tau", "d", "p_d", "tau_w"]
G_LO = [0.0, 5.0, 0.0, 1.0, 60.0]
G_HI = [100.0, 300.0, 0.5, 6.0, 14400.0]
G_X0 = [12.0, 45.0, 0.02, 2.5, 600.0]
F_LO, F_HI, F_X0 = [-50.0, -200.0, -200.0], [50.0, 200.0, 200.0], [3.0, 12.0, 12.0]  # a, b, c
STARTS = [(p, t) for p in (2.0, 2.6, 3.3) for t in (300.0, 1800.0, 5400.0)]  # (p_d, tau_w)


def road_runs(runs_dir="runs", days=DAYS, include_trail=False, until=None):
    """Runs from the `days` days before `until` (default now)."""
    until = until or datetime.now()
    since = until - timedelta(days=days)
    out = []
    for f in sorted(glob(f"{runs_dir}/*.fit")):
        if Path(f).name[:11] in EXCLUDE:
            continue
        s = next(fitparse.FitFile(f).get_messages("session"), None)
        if s is None:
            continue
        s = s.get_values()
        kinds = ("generic", "trail", "ultra", 67) if include_trail else ("generic",)  # 67: ultra in newer FIT profiles
        if (s.get("sub_sport") in kinds and s.get("start_time") and since <= s["start_time"] < until
                and (s.get("total_timer_time") or 0) >= 60 * MIN_MINUTES and s.get("avg_heart_rate")):
            out.append((f, s["start_time"]))
    return sorted(out, key=lambda x: x[1])


def centered_slope(d, a, half):
    c = lambda x: np.concatenate([[0], np.cumsum(x)])
    S1, Sd, Sa, Sdd, Sda = c(np.ones_like(d)), c(d), c(a), c(d * d), c(d * a)
    i0 = np.searchsorted(d, d - half, "left")
    i1 = np.searchsorted(d, d + half, "right")
    n, sd, sa = S1[i1] - S1[i0], Sd[i1] - Sd[i0], Sa[i1] - Sa[i0]
    sdd, sda = Sdd[i1] - Sdd[i0], Sda[i1] - Sda[i0]
    den = n * sdd - sd * sd
    with np.errstate(divide="ignore", invalid="ignore"):
        g = 100 * (n * sda - sd * sa) / den
    return np.where((n >= 3) & (den > 1e-6), g, 0.0)


def load(path):
    # Read records directly so a field missing from some records stays aligned (as NaN).
    recs = [r.get_values() for r in fitparse.FitFile(path).get_messages("record")]
    recs = [r for r in recs if r.get("timestamp") is not None]
    col = lambda k: np.array([np.nan if r.get(k) is None else r[k] for r in recs], float)
    t = np.array([r["timestamp"].timestamp() for r in recs])
    hr = col("heart_rate")
    v = np.nan_to_num(col("enhanced_speed"))
    d = np.maximum.accumulate(np.nan_to_num(col("distance")))
    a = col("enhanced_altitude")
    a = np.interp(np.arange(len(a)), np.flatnonzero(np.isfinite(a)), a[np.isfinite(a)])
    dt = np.diff(t, prepend=t[0])
    reset = (dt > GAP_S) | (np.arange(len(t)) == 0)
    return dict(t=t - t[0], dt=np.where(reset, 0.0, dt), gap=np.where(reset, dt, 0.0), reset=reset,
                hr=hr, v=v, g=centered_slope(d, a, GRADE_HALF_M))


def has_altitude(path):
    return any(r.get_value("enhanced_altitude") is not None for r in fitparse.FitFile(path).get_messages("record"))


def quad_f(a, b, c=None):
    """c: downhill curvature (default b, the symmetric quadratic)."""
    c = b if c is None else c
    return lambda g: np.maximum(1 + a * (g / 100) + np.where(g < 0, c, b) * (g / 100) ** 2, 0.1)


@njit(cache=True)
def simulate(dt, gap, reset, hr_obs, P, h, k, tau, d, p_d, tau_w):
    n = len(dt)
    hr = np.empty(n)
    W = np.empty(n)
    x, w = np.nan, 0.0
    for i in range(n):  # start from the first valid HR
        if not np.isnan(hr_obs[i]):
            x = hr_obs[i]
            break
    for i in range(n):
        if reset[i]:
            w *= np.exp(-gap[i] / tau_w)
            if not np.isnan(hr_obs[i]):
                x = hr_obs[i]
        else:
            e = np.exp(-dt[i] / tau_w)
            w = w * e + max(0.0, P[i] - p_d) * tau_w * (1.0 - e)
            eq = h + k * P[i] + d * w
            x += (eq - x) * (1.0 - np.exp(-dt[i] / tau))
        hr[i] = x
        W[i] = w
    return hr, W


class Model:
    """Parameters: globals (unless fixed), then a, b, c (unless f is given), then h per run."""

    robust = False

    def __init__(self, runs, f=None, globals_=None):
        self.runs, self.f, self.g = runs, f, globals_
        self.n_g = 0 if globals_ is not None else len(GLOBALS)
        self.n_f = 0 if f is not None else 3

    def unpack(self, x):
        g = self.g if self.g is not None else x[:self.n_g]
        f = self.f if self.f is not None else quad_f(*x[self.n_g:self.n_g + 3])
        return g, f, x[self.n_g + self.n_f:]

    def run_hr(self, x, r, i, slow=True):
        g, f, h = self.unpack(x)
        k, tau, d, p_d, tau_w = g
        return simulate(r["dt"], r["gap"], r["reset"], r["hr"], r["v"] * f(r["g"]), h[i], k, tau,
                        d if slow else 0.0, p_d, tau_w)

    def residuals(self, x):
        out = []
        for i, r in enumerate(self.runs):
            res = (self.run_hr(x, r, i)[0] - r["hr"])[::STRIDE]
            out.append(np.where(np.isnan(res), 0.0, res))
        return np.concatenate(out)

    def fit(self, starts=STARTS, h0=100.0):
        """Least squares from each (p_d, tau_w) start; keeps the best."""
        best = None
        for p_d, tau_w in (starts if self.n_g else [(None, None)]):
            x0 = list(G_X0)[:self.n_g] + list(F_X0)[:self.n_f] + [h0] * len(self.runs)
            if self.n_g:
                x0[GLOBALS.index("p_d")], x0[GLOBALS.index("tau_w")] = p_d, tau_w
            lo = G_LO[:self.n_g] + F_LO[:self.n_f] + [40.0] * len(self.runs)
            hi = G_HI[:self.n_g] + F_HI[:self.n_f] + [220.0] * len(self.runs)
            sparse = dict(jac_sparsity=self._sparsity()) if len(x0) > 1 else {}  # scipy's sparse path fails for n = 1
            sol = least_squares(self.residuals, x0, bounds=(lo, hi), x_scale="jac", **sparse,
                                loss="soft_l1" if self.robust else "linear", f_scale=ROBUST_BPM)
            if best is None or sol.cost < best.cost:
                best = sol
        self.sol = best
        return best

    def _sparsity(self):
        n = [len(r["hr"][::STRIDE]) for r in self.runs]
        shared = self.n_g + self.n_f
        J = np.zeros((sum(n), shared + len(self.runs)), bool)
        J[:, :shared] = True
        r0 = 0
        for i, m in enumerate(n):
            J[r0:r0 + m, shared + i] = True
            r0 += m
        return J


def scored(r, hr):
    """Model minus measured HR, skipping the first 2 min (set by the initial HR)."""
    ok = np.isfinite(r["hr"]) & (r["t"] > 120)
    return hr[ok] - r["hr"][ok]


def cross_validate(runs, f=None):
    """Held-out errors and predictions for every run; each fold refits everything on the
    other runs, then only the held-out runs' baselines."""
    preds = {}
    for k in range(N_FOLDS):
        test = [i for i in range(len(runs)) if i % N_FOLDS == k]
        m = Model([r for i, r in enumerate(runs) if i not in test], f=f)
        m.fit()
        g, fk, _ = m.unpack(m.sol.x)
        mt = Model([runs[i] for i in test], f=fk, globals_=g)
        mt.fit()
        for j, i in enumerate(test):
            preds[i] = mt.run_hr(mt.sol.x, runs[i], j)[0]
    err = np.concatenate([scored(runs[i], preds[i]) for i in range(len(runs))])
    return err, preds


def bootstrap(runs, x_best, n_boot, seed=0):
    """Refits on runs resampled with replacement; rows are (globals, a, b, c, median h).
    Seconds within a run are strongly correlated, so the Jacobian understates the spread."""
    rng = np.random.default_rng(seed)
    g = x_best[:len(GLOBALS)]
    start = [(g[GLOBALS.index("p_d")], g[GLOBALS.index("tau_w")])]
    out = []
    for _ in range(n_boot):
        m = Model([runs[i] for i in rng.choice(len(runs), len(runs))])
        m.fit(starts=start)
        x = m.sol.x
        out.append(np.concatenate([x[:len(GLOBALS) + 3], [np.median(x[len(GLOBALS) + 3:])]]))
    return np.array(out)


def main():
    global GRADE_RANGE
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-dir", default="runs", help="folder of .fit files")
    ap.add_argument("--key-run", help=f"activity ID for --plot-key and the pace plot's check point "
                                      f"(default {KEY_RUN} if present)")
    ap.add_argument("--robust", action="store_true", help="soft-L1 loss, for HR with occasional glitches")
    ap.add_argument("--include-trail", action="store_true", help="also fit trail and ultra runs")
    ap.add_argument("--runs", nargs="+", metavar="ID", help="fit exactly these activity IDs, any date or sport")
    ap.add_argument("--grade-range", nargs=2, type=int, metavar=("LO", "HI"),
                    help=f"%% grades to report and tabulate (default {GRADE_RANGE[0]} {GRADE_RANGE[1]})")
    ap.add_argument("--until", type=datetime.fromisoformat, metavar="YYYY-MM-DD",
                    help=f"fit the {DAYS} days before this date instead of before today")
    ap.add_argument("--no-slow", action="store_true", help="switch off the slow stage (d = 0)")
    ap.add_argument("--boot", type=int, default=30)
    ap.add_argument("--table", help="write the grade curves at 1%% steps to this file")
    ap.add_argument("--plot-curve", help="personal grade curve against Garmin, Strava and Minetti")
    ap.add_argument("--plot-key", help="measured vs modeled HR on the key threshold run")
    ap.add_argument("--plot-runs", help="held-out (cross-validated) HR predictions for every run")
    ap.add_argument("--plot-pace-hr", help="GAP pace vs modeled steady-state HR")
    args = ap.parse_args()

    if args.grade_range:
        GRADE_RANGE = tuple(args.grade_range)
    Model.robust = args.robust
    if args.no_slow:  # pin d at ~0; P_d and tau_W are then unidentified, so one start suffices
        j = GLOBALS.index("d")
        G_LO[j], G_HI[j], G_X0[j] = 0.0, 1e-9, 5e-10
        Model.fit.__defaults__ = ([STARTS[0]], 100.0)
    if args.runs:
        sel = sorted(((f, next(fitparse.FitFile(f).get_messages("session")).get_value("start_time"))
                      for i in args.runs for f in glob(f"{args.runs_dir}/{i}*.fit")), key=lambda x: x[1])
    else:
        sel = road_runs(args.runs_dir, include_trail=args.include_trail, until=args.until)
    no_alt = [(p, d) for p, d in sel if not has_altitude(p)]
    for p, d in no_alt:
        print(f"skipping {Path(p).name[:11]} ({d:%Y-%m-%d}): no altitude, so no grade")
    sel = [x for x in sel if x not in no_alt]
    names = [Path(p).name[:11] for p, _ in sel]
    runs = [load(p) for p, _ in sel]
    key = args.key_run or (KEY_RUN if KEY_RUN in names else None)
    ki = names.index(key) if key in names else None
    kind = "selected" if args.runs else "road and trail" if args.include_trail else "road"
    print(f"{len(runs)} {kind} runs in {args.runs_dir}/ "
          f"since {sel[0][1].date()}"
          + (" (robust loss)" if args.robust else ""))
    G = np.concatenate([r["g"][r["v"] > 1.0] for r in runs])
    T = np.concatenate([np.where(r["dt"] > 0, r["dt"], 0.0)[r["v"] > 1.0] for r in runs])  # records can be 1-3 s apart
    print("minutes moving within ±2% of grade:", {k: int(np.sum(T[np.abs(G - k) < 2]) / 60)
                                                 for k in range(GRADE_RANGE[0], GRADE_RANGE[1] + 1, 4)})

    m = Model(runs)
    m.fit()
    x = m.sol.x
    g, f, h = m.unpack(x)
    a, b, c = x[len(GLOBALS):len(GLOBALS) + 3]
    boot = bootstrap(runs, x, args.boot) if args.boot else None
    sd = boot.std(0) if boot is not None else np.zeros(len(GLOBALS) + 4)
    print(f"\nparameters (fit to all runs; ± sd over {args.boot} bootstrap resamples of runs):")
    for name, v, s in zip(GLOBALS + ["a", "b", "c"], list(g) + [a, b, c], sd):
        print(f"  {name:6s} {v:10.4f} ± {s:.4f}")
    print(f"  h_run  median {np.median(h):.1f}, range {h.min():.1f}-{h.max():.1f}, sd {h.std():.1f} bpm")
    print(f"  slow-stage gain d*tau_W = {g[2] * g[4]:.1f} bpm per m/s above P_d")
    best = reported(np.concatenate([x[:len(GLOBALS) + 3], [np.median(h)]]))
    rep = [reported(row) for row in boot] if boot is not None else None
    print("\nreported parameters (less correlated; steady state at the median baseline):")
    for key, label in REPORTED.items():
        s = np.std([r[key] for r in rep]) if rep else 0.0
        cov = (f", {int(np.sum(T[np.abs(G - REPORTED_GRADE[key]) < 2]) / 60)} min of data within ±2%"
               if key in REPORTED_GRADE else "")
        print(f"  {key:8s} {best[key]:9.3f} ± {s:.3f}   {label}{cov}")

    print(f"\n{N_FOLDS}-fold cross-validation over runs (held-out HR error, bpm):")
    curves = {"personal": None, "garmin": np.vectorize(garmin_factor), "strava": _strava_gap_factor,
              "flat (no GAP)": lambda gr: np.ones_like(gr)}
    cv_preds = {}
    for name, fixed in curves.items():
        err, preds = cross_validate(runs, fixed)
        cv_preds[name] = preds
        print(f"  {name:14s} RMSE {np.sqrt(np.mean(err ** 2)):.2f}   median |err| {np.median(np.abs(err)):.2f}")

    print("\npersonal f(grade):")
    for gr in range(GRADE_RANGE[0], GRADE_RANGE[1] + 1, 4):
        s = np.std(quad_f(boot[:, 5], boot[:, 6], boot[:, 7])(gr)) if boot is not None else 0.0
        print(f"  {gr:+4d}%  {f(gr):.3f} ± {s:.3f}   Garmin {garmin_factor(gr):.3f}  "
              f"Strava {float(_strava_gap_factor(np.array([float(gr)]))[0]):.3f}")

    if ki is not None:
        hr_key, W = m.run_hr(x, runs[ki], ki)
        print(f"\n{key}: slow-stage term reaches {g[2] * W.max():.1f} bpm")

    if args.table:
        write_table(args.table, a, b, c, boot, len(runs))
    if args.plot_curve:
        plot_curve(args.plot_curve, f, boot)
    if args.plot_key and ki is not None:
        plot_key(args.plot_key, runs[ki], hr_key, m.run_hr(x, runs[ki], ki, slow=False)[0], sel[ki][1])
    if args.plot_runs:
        plot_runs(args.plot_runs, runs, [d for _, d in sel], cv_preds["personal"])
    if args.plot_pace_hr:
        P_all = np.concatenate([r["v"][r["v"] > 1.5] * f(r["g"][r["v"] > 1.5]) for r in runs])
        plot_pace_hr(args.plot_pace_hr, g, h, boot, np.percentile(P_all, [5, 95]),
                     key_block(sel[ki][0], runs[ki], f) if ki is not None else None,
                     sel[ki][1] if ki is not None else None)


def key_block(path, r, f):
    """GAP speed and mean HR over the key run's longest lap."""
    laps = [lap.get_values() for lap in fitparse.FitFile(path).get_messages("lap")]
    lap = max(laps, key=lambda l: l["total_timer_time"])
    t_start = (lap["start_time"] - laps[0]["start_time"]).total_seconds()
    m = (r["t"] >= t_start) & (r["t"] < t_start + lap["total_timer_time"])
    gap = np.sum(r["v"][m] * f(r["g"][m]) * np.where(r["dt"][m] > 0, r["dt"][m], 1.0)) / lap["total_timer_time"]
    return gap, np.nanmean(r["hr"][m])


PACE_SLOW, PACE_FAST = 1609.344 / 600, 1609.344 / 480  # 10:00 and 8:00 per mile, m/s
REPORTED = {"HR_10": "steady-state HR at 10:00/mi GAP (bpm)",
            "HR_8": "steady-state HR at 8:00/mi GAP (bpm)",
            "rise": "HR_8 - HR_10 (bpm)",
            "fast": "fraction of that rise from k (arrives on timescale tau)",
            "f_up5": "f(+5%)",
            "f_dn5": "f(-5%)",
            "f_up10": "f(+10%)",
            "f_dn10": "f(-10%)"}
REPORTED_GRADE = {"f_up5": 5, "f_dn5": -5, "f_up10": 10, "f_dn10": -10}


def reported(row):
    """Reporting parameters from a bootstrap row (globals, a, b, c, baseline)."""
    k, tau, d, p_d, tau_w = row[:len(GLOBALS)]
    f = quad_f(*row[len(GLOBALS):len(GLOBALS) + 3])
    ss = lambda P: row[-1] + k * P + d * tau_w * max(0.0, P - p_d)
    rise = ss(PACE_FAST) - ss(PACE_SLOW)
    return dict(HR_10=ss(PACE_SLOW), HR_8=ss(PACE_FAST), rise=rise, fast=k * (PACE_FAST - PACE_SLOW) / rise,
                **{key: float(f(float(gr))) for key, gr in REPORTED_GRADE.items()})


def write_table(path, a, b, c, boot, n_runs):
    gr = np.arange(GRADE_RANGE[0], GRADE_RANGE[1] + 1, 1.0)
    sd = np.std([quad_f(*abc)(gr) for abc in boot[:, 5:8]], axis=0) if boot is not None else 0 * gr
    cols = [gr, quad_f(a, b, c)(gr), sd, np.vectorize(garmin_factor)(gr), _strava_gap_factor(gr), _minetti_gap_factor(gr)]
    header = (f"Grade adjustment factors, from running_hr_gap_model.py ({datetime.now():%Y-%m-%d}).\n"
              f"personal: heart-rate model fit to {n_runs} runs; f = 1 + a*x + (b if x > 0 else c)*x^2 with x = grade/100, "
              f"a = {a:.4f}, b = {b:.4f}, c = {c:.4f}.\n"
              f"personal_sd: sd over {0 if boot is None else len(boot)} bootstrap resamples of runs.\n"
              "garmin: fit to Enduro 3 recorded GAP (gap_datafield); strava: gap_calculator table; "
              "minetti: Minetti et al. (2002).\n"
              "grade_pct  personal  personal_sd  garmin  strava  minetti")
    np.savetxt(path, np.column_stack(cols), fmt=["%+5.0f"] + ["%9.4f"] * 5, header=header)


COLORS = dict(blue="#2a78d6", orange="#eb6834", aqua="#1baf7a", purple="#8a5cd1", ink="#6b6a64")


def _mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def plot_curve(path, f, boot):
    plt = _mpl()
    c = COLORS
    gx = np.linspace(min(-15, GRADE_RANGE[0] - 3), max(18, GRADE_RANGE[1] + 3), 300)
    fig, ax = plt.subplots(figsize=(4.5, 4.5))
    ax.axhline(1, color=c["ink"], lw=0.6, alpha=0.5)
    ax.axvline(0, color=c["ink"], lw=0.6, alpha=0.5)
    ax.plot(gx, _minetti_gap_factor(gx), color=c["aqua"], lw=2, ls="--", label=r"Minetti et al.\ (2002)")
    ax.plot(gx, _strava_gap_factor(gx), color=c["orange"], lw=2, label="Strava")
    gin, gout = gx[gx <= 14], gx[gx >= 14]  # Garmin's table ends at +14%; beyond it is extrapolated
    ax.plot(gin, [garmin_factor(v) for v in gin], color=c["blue"], lw=2, label="Garmin")
    ax.plot(gout, [garmin_factor(v) for v in gout], color=c["blue"], lw=2, ls=":")
    inside = (gx >= GRADE_RANGE[0]) & (gx <= GRADE_RANGE[1])
    if boot is not None:
        curves = np.array([quad_f(*abc)(gx) for abc in boot[:, 5:8]])
        lo, hi = np.percentile(curves, [16, 84], axis=0)
        ax.fill_between(gx[inside], lo[inside], hi[inside], color=c["purple"], alpha=0.25, lw=0)
    ax.plot(gx[inside], f(gx[inside]), color=c["purple"], lw=2, label="Personal, from heart rate")
    for part in (gx <= GRADE_RANGE[0], gx >= GRADE_RANGE[1]):
        ax.plot(gx[part], f(gx[part]), color=c["purple"], lw=2, ls=":")
    ax.set_xlim(gx[0], gx[-1])
    ax.set_xlabel(r"Grade (\%)")
    ax.set_ylabel("Grade adjustment factor")
    ax.set_box_aspect(1)
    ax.legend(loc="upper left", fontsize=8)
    ax.text(0.98, 0.02, "Personal: band is 68\\% over bootstrap\nresamples of runs. Dotted: extrapolated",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=6.5, color=c["ink"])
    fig.tight_layout()
    fig.savefig(path)


def plot_key(path, r, hr, hr_noslow, date):
    plt = _mpl()
    c = COLORS
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    tm = r["t"] / 60
    ax.plot(tm, r["hr"], color=c["ink"], lw=1, label="Measured")
    ax.plot(tm, hr, color=c["aqua"], lw=1.5, label="Model")
    ax.plot(tm, hr_noslow, color=c["orange"], lw=1.2, ls="--", label="Model, slow stage off")
    ax.set_xlabel("Time (min)")
    ax.set_ylabel("Heart rate (bpm)")
    ax.set_title(f"{date:%b %d}", fontsize=9)
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(path)


def plot_runs(path, runs, dates, preds):
    plt = _mpl()
    c = COLORS
    ncol = 4
    nrow = -(-len(runs) // ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(12, 2.0 * nrow), squeeze=False)
    for i, (r, date) in enumerate(zip(runs, dates)):
        ax = axes[i // ncol][i % ncol]
        rmse = np.sqrt(np.mean(scored(r, preds[i]) ** 2))
        ax.plot(r["t"] / 60, r["hr"], color=c["ink"], lw=0.7)
        ax.plot(r["t"] / 60, preds[i], color=c["aqua"], lw=1.1)
        ax.set_title(f"{date:%b %d}  RMSE {rmse:.1f}", fontsize=8)
        ax.tick_params(labelsize=7)
    for j in range(len(runs), nrow * ncol):
        axes[j // ncol][j % ncol].axis("off")
    for ax in axes[-1]:
        ax.set_xlabel("min", fontsize=7)
    fig.legend(handles=[plt.Line2D([], [], color=c["ink"], lw=1, label="Measured HR"),
                        plt.Line2D([], [], color=c["aqua"], lw=1.5,
                                   label="Model, held out (fit without this run; only its baseline refit)")],
               loc="lower right", fontsize=8, bbox_to_anchor=(0.98, 0.01))
    fig.tight_layout()
    fig.savefig(path)


def plot_pace_hr(path, g, h_fit, boot, p_range, key, key_date):
    """Steady state: HR = h + k*P + d*tau_W*max(0, P - P_d)."""
    plt = _mpl()
    from matplotlib.ticker import FuncFormatter
    c = COLORS
    ss = lambda gg, h0, P: h0 + gg[0] * P + gg[2] * gg[4] * np.maximum(0, P - gg[3])
    h0, h_sd = np.median(h_fit), np.std(h_fit)
    P = np.linspace(2.0, 4.6, 300)
    hr = ss(g, h0, P)
    mile = 1609.344 / 60  # pace (min/mi) = mile / speed (m/s)
    fig, ax = plt.subplots(figsize=(4.8, 4.8))
    ax.fill_betweenx(mile / P, hr - h_sd, hr + h_sd, color=c["aqua"], alpha=0.15, lw=0,
                     label=rf"day-to-day baseline, $\pm${h_sd:.1f} bpm")
    if boot is not None:
        bs = np.array([ss(row[:5], row[-1], P) for row in boot])
        lo, hi = np.percentile(bs, [16, 84], axis=0)
        ax.fill_betweenx(mile / P, lo, hi, color=c["aqua"], alpha=0.35, lw=0, label=r"fit uncertainty (68\%)")
    inside = (P >= p_range[0]) & (P <= p_range[1])
    ax.plot(hr[inside], mile / P[inside], color=c["aqua"], lw=2, label="steady state, typical day")
    for part in (P <= p_range[0], P >= p_range[1]):
        ax.plot(hr[part], mile / P[part], color=c["aqua"], lw=2, ls=":")
    if key is not None:
        gap, key_hr = key
        ax.plot(key_hr, mile / gap, "o", color=c["orange"], ms=6, mec="white", mew=0.8,
                label=f"{key_date:%b %d} longest lap (measured mean)")
    ax.invert_yaxis()
    ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{int(y)}:{int(round(60 * (y % 1))):02d}"))
    ax.set_xlabel("Modeled steady-state heart rate (bpm)")
    ax.set_ylabel("Grade-adjusted pace (min/mi)")
    ax.set_box_aspect(1)
    ax.legend(fontsize=7.5, loc="upper left")
    ax.text(0.98, 0.02, "includes the slow stage at equilibrium\n" r"dotted: outside 5--95\% of paces run",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=6.5, color=c["ink"])
    fig.tight_layout()
    fig.savefig(path)


if __name__ == "__main__":
    main()
