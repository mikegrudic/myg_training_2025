"""Personalized grade-adjusted pace from heart rate.

    dHR/dt = (HR_eq - HR) / tau        (tau_up while rising, tau_down while falling)
    HR_eq  = h_run + k * P + k_s * S + d * W
    P      = v * f(grade) * (c_walk if walking)   grade-adjusted speed; f(0) = 1
    dS/dt  = (P - S) / tau_s           slow component of the response
    dW/dt  = max(0, P - P_d) - W / tau_W

f is extended linearly past its end knots. With SEPARATE_WALK, walking seconds
(cadence below WALK_CADENCE) get their own cost multiplier c_walk. h_run is a per-run baseline. S lets HR keep creeping toward equilibrium over
minutes at any effort. W is recent effort above a threshold speed P_d,
leaking away with time constant tau_W (bounded below at 20 min so it can't
stand in for S), so drift builds only while running hard and fades afterwards. f is piecewise linear on KNOTS.

Fit to road runs (sub_sport generic) from the last DAYS days; every third run
is held out to compare f against Garmin's and Strava's curves and against no
grade adjustment, each with the other parameters refit.

    python running_hr_gap_model.py [--plot out.png]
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

from fitfile_parsing import fitfile_to_data

sys.path.insert(0, "gap_datafield/reference")
sys.path.insert(0, "gap_calculator")
from gap_model import factor as garmin_factor  # noqa: E402
from elevation_profile import _minetti_gap_factor, _strava_gap_factor  # noqa: E402

DAYS = 91
MIN_MINUTES = 15
GRADE_HALF_M = 20.0
GAP_S = 5.0  # a timestamp gap longer than this restarts the HR state
STRIDE = 5  # fit every 5th second; HR is heavily autocorrelated anyway
KNOTS = np.array([-12, -8, -4, 0, 4, 8, 12, 16], float)
I0 = int(np.where(KNOTS == 0)[0][0])
TEST_EVERY = 3
EXCLUDE = {"25064680906": "chest strap not recording; wrist HR has spurious spikes to ~160"}
WALK_CADENCE = 75  # steps/min per foot; running sits around 85-95, walking 55-65
EXTRAPOLATE = True
SEPARATE_WALK = False  # walking is rare on road runs; fitting c_walk changes f by < 0.02
DRIFT_STARTS = [(p, t) for p in (2.8, 3.3, 3.8) for t in (1800.0, 3600.0, 7200.0)]
KEY_RUN = "25042491620"  # threshold run that pins down drift; always trained on


def road_runs(days=DAYS):
    since = datetime.now() - timedelta(days=days)
    out = []
    for f in sorted(glob("runs/*.fit")):
        s = next(fitparse.FitFile(f).get_messages("session"), None)
        if s is None:
            continue
        s = s.get_values()
        if Path(f).name[:11] in EXCLUDE:
            continue
        if (s.get("sub_sport") == "generic" and s.get("start_time") and s["start_time"] >= since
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
    data, _ = fitfile_to_data(path)
    t = np.array([x.timestamp() for x in data["timestamp"]])
    hr = np.asarray(data["heart_rate"], float)
    v = np.nan_to_num(np.asarray(data["enhanced_speed"], float))
    d = np.maximum.accumulate(np.nan_to_num(np.asarray(data["distance"], float)))
    a = np.asarray(data["enhanced_altitude"], float)
    a = np.interp(np.arange(len(a)), np.flatnonzero(np.isfinite(a)), a[np.isfinite(a)])
    cad = np.asarray(data.get("cadence", np.full(len(t), np.nan)), float)
    walk = np.nan_to_num(cad, nan=WALK_CADENCE) < WALK_CADENCE
    dt = np.diff(t, prepend=t[0])
    reset = (dt > GAP_S) | (np.arange(len(t)) == 0)
    return dict(t=t - t[0], dt=np.where(reset, 0.0, dt), gap=np.where(reset, dt, 0.0), reset=reset,
                hr=hr, v=v, g=centered_slope(d, a, GRADE_HALF_M), walk=walk)


def interp(x, xp, fp):
    """Piecewise linear through (xp, fp); linear past the ends if EXTRAPOLATE, else flat."""
    y = np.interp(x, xp, fp)
    if EXTRAPOLATE:
        lo, hi = x < xp[0], x > xp[-1]
        y = np.where(lo, fp[0] + (fp[1] - fp[0]) / (xp[1] - xp[0]) * (x - xp[0]), y)
        y = np.where(hi, fp[-1] + (fp[-1] - fp[-2]) / (xp[-1] - xp[-2]) * (x - xp[-1]), y)
    return y


@njit(cache=True)
def simulate(dt, gap, reset, hr_obs, P, h, k, k_s, tau_s, tau_up, tau_down, d, p_d, tau_w):
    n = len(dt)
    hr = np.empty(n)
    W = np.empty(n)
    x, w, sl = np.nan, 0.0, 0.0
    for i in range(n):  # start from the first valid HR
        if not np.isnan(hr_obs[i]):
            x = hr_obs[i]
            break
    for i in range(n):
        if reset[i]:
            w *= np.exp(-gap[i] / tau_w)
            sl *= np.exp(-gap[i] / tau_s)
            if not np.isnan(hr_obs[i]):
                x = hr_obs[i]
        else:
            e = np.exp(-dt[i] / tau_w)
            w = w * e + max(0.0, P[i] - p_d) * tau_w * (1.0 - e)
            es = np.exp(-dt[i] / tau_s)
            sl = sl * es + P[i] * (1.0 - es)
            eq = h + k * P[i] + k_s * sl + d * w
            tau = tau_up if eq > x else tau_down
            x += (eq - x) * (1.0 - np.exp(-dt[i] / tau))
        hr[i] = x
        W[i] = w
    return hr, W


GLOBALS = ["k", "k_s", "tau_s", "tau_up", "tau_down", "d", "p_d", "tau_w", "c_walk"]
G_LO = [0.0, 0.0, 60.0, 5.0, 5.0, 0.0, 1.0, 1200.0, 0.3]
G_HI = [100.0, 100.0, 1800.0, 300.0, 300.0, 0.5, 6.0, 14400.0, 4.0]
G_X0 = [10.0, 5.0, 400.0, 40.0, 50.0, 0.001, 3.5, 2400.0, 1.0]


class Model:
    """Parameter vector: globals, then f at the nonzero knots (if free), then h per run."""

    def __init__(self, runs, fixed_f=None, fixed_globals=None, drift=True):
        self.runs, self.fixed_f, self.fixed_globals, self.drift = runs, fixed_f, fixed_globals, drift
        self.n_g = 0 if fixed_globals is not None else len(GLOBALS)
        self.n_f = 0 if (fixed_f is not None or fixed_globals is not None) else len(KNOTS) - 1

    def unpack(self, x):
        g = self.fixed_globals if self.fixed_globals is not None else x[:self.n_g]
        if self.fixed_f is not None:
            f = self.fixed_f
        else:
            fk = np.insert(x[self.n_g:self.n_g + self.n_f], I0, 1.0)
            f = lambda grade: interp(grade, KNOTS, fk)
        return g, f, x[self.n_g + self.n_f:]

    def run_hr(self, x, r, i, drift=True):
        g, f, h = self.unpack(x)
        k, k_s, tau_s, tau_up, tau_down, d, p_d, tau_w, c_walk = g
        P = r["v"] * f(r["g"]) * np.where(r["walk"], c_walk, 1.0)
        return simulate(r["dt"], r["gap"], r["reset"], r["hr"], P, h[i], k, k_s, tau_s, tau_up, tau_down,
                        d if drift else 0.0, p_d, tau_w)

    def residuals(self, x):
        out = []
        for i, r in enumerate(self.runs):
            hr, _ = self.run_hr(x, r, i)
            res = (hr - r["hr"])[::STRIDE]
            out.append(np.where(np.isnan(res), 0.0, res))
        return np.concatenate(out)

    def fit(self, h0=140.0, starts=((3.5, 900.0),)):
        """Least squares from each (p_d, tau_w) start; keeps the best."""
        best = None
        for p_d, tau_w in starts:
            g0 = list(G_X0)
            g0[6], g0[7] = p_d, tau_w
            sol = self._fit(g0, h0)
            if best is None or sol.cost < best.cost:
                best = sol
        self.sol = best
        return best

    def _fit(self, g0, h0):
        x0 = g0[:self.n_g] + [1.0] * self.n_f + [h0] * len(self.runs)
        lo = G_LO[:self.n_g] + [0.3] * self.n_f + [40.0] * len(self.runs)
        hi = G_HI[:self.n_g] + [4.0] * self.n_f + [220.0] * len(self.runs)
        if self.n_g and not self.drift:
            i = GLOBALS.index("d")
            x0[i], hi[i] = 0.0, 1e-12
        if self.n_g and not SEPARATE_WALK:
            i = GLOBALS.index("c_walk")
            x0[i], lo[i], hi[i] = 1.0, 1.0 - 1e-12, 1.0
        if self.n_f:  # start f at Garmin's curve
            x0[self.n_g:self.n_g + self.n_f] = [garmin_factor(k) for k in KNOTS if k != 0]
        sparsity = self._sparsity()
        return least_squares(self.residuals, x0, bounds=(lo, hi), jac_sparsity=sparsity, x_scale="jac")

    def _sparsity(self):
        n = [len(r["hr"][::STRIDE]) for r in self.runs]
        rows = sum(n)
        J = np.zeros((rows, self.n_g + self.n_f + len(self.runs)), bool)
        J[:, :self.n_g + self.n_f] = True
        r0 = 0
        for i, m in enumerate(n):
            J[r0:r0 + m, self.n_g + self.n_f + i] = True
            r0 += m
        return J

    def errors(self, x):
        res = []
        for i, r in enumerate(self.runs):
            hr, _ = self.run_hr(x, r, i)
            ok = np.isfinite(r["hr"]) & (r["t"] > 120)  # skip the start, set by the initial HR
            res.append(hr[ok] - r["hr"][ok])
        return np.concatenate(res)

    def rmse(self, x):
        return np.sqrt(np.mean(self.errors(x) ** 2))

    def mae_median(self, x):
        return np.median(np.abs(self.errors(x)))


def bootstrap_knots(train, x_best, n_boot, seed=0):
    """Knot values refit on runs resampled with replacement. Seconds within a run
    are strongly correlated, so the Jacobian understates the uncertainty."""
    rng = np.random.default_rng(seed)
    g = x_best[:len(GLOBALS)]
    starts = ((g[GLOBALS.index("p_d")], g[GLOBALS.index("tau_w")]),)
    out = []
    for _ in range(n_boot):
        m = Model([train[i] for i in rng.choice(len(train), len(train))])
        m.fit(starts=starts)
        out.append(np.insert(m.sol.x[m.n_g:m.n_g + m.n_f], I0, 1.0))
    return np.array(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plot")
    ap.add_argument("--boot", type=int, default=30)
    ap.add_argument("--plot-runs", help="measured vs modeled HR for every run")
    ap.add_argument("--plot-curve", help="personal grade curve against Garmin, Strava and Minetti")
    ap.add_argument("--table", help="write the grade curves at 1%% steps to this file")
    args = ap.parse_args()

    sel = road_runs()
    names = [p.split("/")[-1][:11] for p, _ in sel]
    runs = [load(p) for p, _ in sel]
    test_idx = [i for i in range(len(runs)) if i % TEST_EVERY == 1 and names[i] != KEY_RUN]
    train_idx = [i for i in range(len(runs)) if i not in test_idx]
    print(f"{len(runs)} road runs since {sel[0][1].date()}: {len(train_idx)} train, {len(test_idx)} test")

    G = np.concatenate([r["g"][r["v"] > 1.0] for r in runs])
    print("minutes moving per knot bin:",
          {int(k): int(np.sum(np.abs(G - k) < 2.5) / 60) for k in KNOTS})

    train = [runs[i] for i in train_idx]
    test = [runs[i] for i in test_idx]
    curves = {
        "personal": (None, True),
        "personal, no drift": (None, False),
        "garmin": (np.vectorize(garmin_factor), True),
        "strava": (_strava_gap_factor, True),
        "flat (no GAP)": (lambda g: np.ones_like(g), True),
    }
    fitted = {}
    print("\nRMSE and median |error| (bpm) on training and held-out runs:")
    print(f"{'curve':18s} {'train':>6s} {'test':>6s} {'med':>5s}     k   k_s tau_s tau_up tau_dn      d   P_d  tau_W c_walk")
    for name, (fixed, drift) in curves.items():
        m = Model(train, fixed_f=fixed, drift=drift)
        m.fit(starts=DRIFT_STARTS)
        g, f, _ = m.unpack(m.sol.x)
        # test: keep globals and f, refit only each test run's baseline
        mt = Model(test, fixed_f=f, fixed_globals=g)
        mt.fit()
        fitted[name] = (m, mt)
        print(f"{name:18s} {m.rmse(m.sol.x):6.2f} {mt.rmse(mt.sol.x):6.2f} {mt.mae_median(mt.sol.x):5.2f}  "
              f"{g[0]:5.1f} {g[1]:5.1f} {g[2]:5.0f} {g[3]:6.0f} {g[4]:6.0f} {g[5]:6.4f} {g[6]:5.2f} {g[7]:6.0f} {g[8]:6.2f}")

    m = fitted["personal"][0]
    fk = np.insert(m.sol.x[m.n_g:m.n_g + m.n_f], I0, 1.0)
    se = bootstrap_knots(train, m.sol.x, args.boot).std(0) if args.boot else np.zeros_like(fk)
    print(f"\npersonal f(grade), ± sd over {args.boot} bootstrap resamples of training runs:")
    for k, v, s in zip(KNOTS, fk, se):
        print(f"  {k:+5.0f}%  {v:.3f} ± {s:.3f}   Garmin {garmin_factor(k):.3f}  Strava {float(_strava_gap_factor(k)):.3f}")

    ki = train_idx.index(names.index(KEY_RUN))
    r = runs[names.index(KEY_RUN)]
    hr_d, W = m.run_hr(m.sol.x, r, ki)
    hr_nd, _ = m.run_hr(m.sol.x, r, ki, drift=False)
    g = m.sol.x[:m.n_g]
    print(f"\n{KEY_RUN} (Nov 11): drift term at end {g[5] * W[-1]:.1f} bpm, max {g[5] * W.max():.1f} bpm")
    print("drift term (max bpm) per training run:")
    for j, i in enumerate(train_idx):
        _, Wj = m.run_hr(m.sol.x, runs[i], j)
        print(f"  {names[i]} {sel[i][1].date()}  {g[5] * Wj.max():5.1f}")

    if args.plot:
        plot(args.plot, fk, se, r, hr_d, hr_nd)
    if args.table:
        write_table(args.table, fk, se, args.boot, len(train))
    if args.plot_curve:
        plot_curve(args.plot_curve, fk, se, args.boot)
    if args.plot_runs:
        mt = fitted["personal"][1]
        fits = {}
        for j, i in enumerate(train_idx):
            fits[i] = ("train", m.run_hr(m.sol.x, runs[i], j)[0])
        for j, i in enumerate(test_idx):
            fits[i] = ("held out", mt.run_hr(mt.sol.x, runs[i], j)[0])
        plot_runs(args.plot_runs, runs, [d for _, d in sel], fits)


def plot(path, fk, se, r, hr_d, hr_nd):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    blue, orange, purple, ink = "#2a78d6", "#eb6834", "#1baf7a", "#6b6a64"
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 3.8))
    gx = np.linspace(KNOTS[0], KNOTS[-1], 300)
    a1.axhline(1, color=ink, lw=0.6, alpha=0.5)
    a1.axvline(0, color=ink, lw=0.6, alpha=0.5)
    a1.plot(gx, [garmin_factor(x) for x in gx], color=blue, lw=2, label="Garmin")
    a1.plot(gx, _strava_gap_factor(gx), color=orange, lw=2, label="Strava")
    a1.errorbar(KNOTS, fk, yerr=se, fmt="o-", color=purple, lw=2, ms=4, capsize=0, label="Personal (HR)")
    a1.set_xlabel(r"Grade (\%)")
    a1.set_ylabel("GAP speed / actual speed")
    a1.legend(fontsize=8, loc="upper left")
    tm = r["t"] / 60
    a2.plot(tm, r["hr"], color=ink, lw=1, label="Measured")
    a2.plot(tm, hr_d, color=purple, lw=1.5, label="Model")
    a2.plot(tm, hr_nd, color=orange, lw=1.2, ls="--", label="Model, drift term off")
    a2.set_xlabel("Time (min)")
    a2.set_ylabel("Heart rate (bpm)")
    a2.set_title("Nov 11 threshold run", fontsize=9)
    a2.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(path)


def write_table(path, fk, se, n_boot, n_train):
    g = np.arange(KNOTS[0], KNOTS[-1] + 1, 1.0)
    cols = [g, interp(g, KNOTS, fk), np.interp(g, KNOTS, se), np.vectorize(garmin_factor)(g),
            _strava_gap_factor(g), _minetti_gap_factor(g)]
    header = (f"Grade adjustment factors, from running_hr_gap_model.py ({datetime.now():%Y-%m-%d}).\n"
              f"personal: heart-rate model fit to {n_train} road runs; piecewise linear through knots at "
              f"{', '.join(f'{k:+.0f}' for k in KNOTS)}%.\n"
              f"personal_sd: sd over {n_boot} bootstrap resamples of runs; exact at knots, linearly "
              f"interpolated between.\n"
              "garmin: fit to Enduro 3 recorded GAP (gap_datafield); strava: gap_calculator table; "
              "minetti: Minetti et al. (2002).\n"
              "grade_pct  personal  personal_sd  garmin  strava  minetti")
    np.savetxt(path, np.column_stack(cols), fmt=["%+5.0f"] + ["%9.4f"] * 5, header=header)


def plot_curve(path, fk, se, n_boot):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    blue, orange, aqua, purple, ink = "#2a78d6", "#eb6834", "#1baf7a", "#8a5cd1", "#6b6a64"
    gx = np.linspace(-15, 18, 300)
    fig, ax = plt.subplots(figsize=(4.5, 4.5))
    ax.axhline(1, color=ink, lw=0.6, alpha=0.5)
    ax.axvline(0, color=ink, lw=0.6, alpha=0.5)
    ax.plot(gx, _minetti_gap_factor(gx), color=aqua, lw=2, ls="--", label=r"Minetti et al.\ (2002)")
    ax.plot(gx, _strava_gap_factor(gx), color=orange, lw=2, label="Strava")
    gin, gout = gx[gx <= 14], gx[gx >= 14]  # Garmin's table ends at +14%; beyond it is extrapolated
    ax.plot(gin, [garmin_factor(x) for x in gin], color=blue, lw=2, label="Garmin")
    ax.plot(gout, [garmin_factor(x) for x in gout], color=blue, lw=2, ls=":")
    ax.errorbar(KNOTS, fk, yerr=se, fmt="o-", color=purple, lw=2, ms=4.5, mec="white", mew=0.6,
                elinewidth=1.2, capsize=0, label="Personal, from heart rate")
    ax.set_xlim(-15, 18)
    ax.set_xlabel(r"Grade (\%)")
    ax.set_ylabel("Grade adjustment factor")
    ax.set_box_aspect(1)
    ax.legend(loc="upper left", fontsize=8)
    ax.text(0.98, 0.02, f"Personal: f(0) = 1; error bars: sd over\n{n_boot} bootstrap resamples of runs. "
            "Dotted: Garmin extrapolated",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=6.5, color=ink)
    fig.tight_layout()
    fig.savefig(path)


def plot_runs(path, runs, dates, fits):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    green, orange, ink = "#1baf7a", "#eb6834", "#6b6a64"
    ncol = 4
    nrow = -(-len(runs) // ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(12, 2.0 * nrow), squeeze=False)
    for i, (r, date) in enumerate(zip(runs, dates)):
        ax = axes[i // ncol][i % ncol]
        kind, hr = fits[i]
        ok = np.isfinite(r["hr"]) & (r["t"] > 120)
        rmse = np.sqrt(np.mean((hr[ok] - r["hr"][ok]) ** 2))
        tm = r["t"] / 60
        ax.plot(tm, r["hr"], color=ink, lw=0.7)
        ax.plot(tm, hr, color=green if kind == "train" else orange, lw=1.1)
        ax.set_title(f"{date:%b %d}  {kind}  RMSE {rmse:.1f}", fontsize=8)
        ax.tick_params(labelsize=7)
    for j in range(len(runs), nrow * ncol):
        axes[j // ncol][j % ncol].axis("off")
    for ax in axes[-1]:
        ax.set_xlabel("min", fontsize=7)
    fig.legend(handles=[plt.Line2D([], [], color=ink, lw=1, label="Measured HR"),
                        plt.Line2D([], [], color=green, lw=1.5, label="Model (training run)"),
                        plt.Line2D([], [], color=orange, lw=1.5, label="Model (held out: only baseline refit)")],
               loc="lower right", fontsize=8, ncol=1, bbox_to_anchor=(0.98, 0.01))
    fig.tight_layout()
    fig.savefig(path)


if __name__ == "__main__":
    main()
