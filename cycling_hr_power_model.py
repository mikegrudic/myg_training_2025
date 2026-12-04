"""Heart rate from power on virtual rides.

    dHR/dt = (HR_eq - HR) / tau
    HR_eq  = h_ride + k * P + d * W
    P      = (power + C(cadence)) / 100 W,   C = c_cad * (cadence - CAD_REF) by default
    dW/dt  = max(0, P - P_d) - W / tau_W,   P_d = 0 unless --threshold

The same dynamics as running_hr_gap_model.py, with power in place of grade-adjusted
speed: h_ride is a per-ride baseline and W a slow stage that makes HR creep up during
sustained efforts. The steady state is linear in P unless --threshold frees P_d; held-out
error doesn't support the threshold, because low-power riding rarely lasts long enough to
show whether HR drifts there. c_cad charges each rpm above CAD_REF as extra watts (the
work of moving the legs); coasting (cadence 0) adds nothing.

Cross-validation over rides reports held-out error two ways: with each held-out
ride's baseline refit (tests the response to power), and with it predicted in
advance from the training rides nearest in date (tests real prediction).

    python cycling_hr_power_model.py [--rides-dir rides] [--days 120] [--no-cadence] [--cad-form linear|quad|cubic] [--no-slow]
        [--threshold] [--boot N] [--plot-rides r.png] [--plot-power-hr p.png]
"""

import argparse
from datetime import datetime, timedelta
from glob import glob
from pathlib import Path

import fitparse
import numpy as np
from scipy.optimize import least_squares

from running_hr_gap_model import GAP_S, N_FOLDS, STRIDE, scored, simulate

DAYS = 120
MIN_MINUTES = 15
CAD_REF = 80.0  # about the median pedaling cadence
CAD_FORMS = ("linear", "quad", "cubic")
FLAT_HR_S = 90  # identical HR for longer than this is a stuck sensor
N_NEAR = 5  # training rides nearest in date whose mean baseline predicts a held-out ride's
EXCLUDE = {}

GLOBALS = ["k", "tau", "d", "p_d", "tau_w", "c_cad", "c_cad2"]
G_LO = [0.0, 5.0, 0.0, 0.5, 60.0, -10.0, -1.0]
G_HI = [100.0, 300.0, 0.5, 5.0, 14400.0, 10.0, 1.0]
G_X0 = [15.0, 40.0, 0.02, 0.0, 600.0, 0.0, 0.0]  # pinned globals keep these values
P_D_STARTS = (1.5, 2.0, 2.5)
TAU_W_STARTS = (300.0, 1800.0, 5400.0)
REPORT_W = (150, 200, 250)


def recent_rides(rides_dir="rides", days=DAYS):
    """(path, start time) of rides of at least MIN_MINUTES in the last `days` days, oldest first."""
    cut = datetime.now() - timedelta(days=days)
    out = []
    for p in glob(f"{rides_dir}/*.fit"):
        if Path(p).name[:11] in EXCLUDE:
            continue
        s = next(fitparse.FitFile(p).get_messages("session")).get_values()
        if s["start_time"] >= cut and (s.get("total_timer_time") or 0) >= 60 * MIN_MINUTES:
            out.append((p, s["start_time"]))
    return sorted(out, key=lambda x: x[1])


def load(path):
    recs = [r.get_values() for r in fitparse.FitFile(path).get_messages("record")]
    recs = [r for r in recs if r.get("timestamp") is not None]
    col = lambda k: np.array([np.nan if r.get(k) is None else r[k] for r in recs], float)
    t = np.array([r["timestamp"].timestamp() for r in recs])
    hr, w, cad = col("heart_rate"), np.nan_to_num(col("power")), np.nan_to_num(col("cadence"))
    hr[hr < 40] = np.nan  # strap dropout
    flat = np.r_[0, np.cumsum(np.diff(hr) != 0)]  # label runs of identical HR
    run_len = np.bincount(flat)[flat]
    hr[run_len * np.median(np.diff(t)) > FLAT_HR_S] = np.nan  # strap holding its last value
    end = np.flatnonzero(np.convolve(w, np.ones(30) / 30, "same") > 50)[-1] + 1  # drop the post-ride tail
    t, hr, w, cad = t[:end], hr[:end], w[:end], cad[:end]
    dt = np.diff(t, prepend=t[0])
    reset = (dt > GAP_S) | (np.arange(len(t)) == 0)
    return dict(t=t - t[0], dt=np.where(reset, 0.0, dt), gap=np.where(reset, dt, 0.0), reset=reset,
                hr=hr, w=w, cad=cad)


def cadence_watts(g, cad, form):
    """Watts-equivalent of pedaling at `cad` rather than CAD_REF; c_cad is the slope at CAD_REF
    (W per rpm). quad adds c_cad2 (W per rpm^2); cubic is internal work growing as cadence^3."""
    x = np.asarray(cad, float) - CAD_REF
    if form == "cubic":
        out = g["c_cad"] * CAD_REF / 3 * ((x / CAD_REF + 1) ** 3 - 1)
    else:
        out = g["c_cad"] * x + (g["c_cad2"] * x ** 2 if form == "quad" else 0.0)
    return np.where(np.asarray(cad) > 0, out, 0.0)  # coasting


class Model:
    """Parameters: the free globals (unless globals_ is given), then h per ride."""

    def __init__(self, rides, free=None, globals_=None):
        self.rides, self.g = rides, globals_
        self.free = free if free is not None else list(GLOBALS)
        self.n_g = 0 if globals_ is not None else len(self.free)

    def full(self, x):
        """All globals by name: fitted ones from x, the rest at their pinned values."""
        if self.g is not None:
            return dict(self.g), x
        g = dict(zip(GLOBALS, G_X0))
        g.update(zip(self.free, x[:self.n_g]))
        return g, x[self.n_g:]

    cad_form = "linear"

    def power(self, g, r):
        return (r["w"] + cadence_watts(g, r["cad"], self.cad_form)) / 100.0

    def ride_hr(self, x, r, i):
        g, h = self.full(x)
        return simulate(r["dt"], r["gap"], r["reset"], r["hr"], self.power(g, r), h[i],
                        g["k"], g["tau"], g["d"], g["p_d"], g["tau_w"])

    def residuals(self, x):
        out = []
        for i, r in enumerate(self.rides):
            res = (self.ride_hr(x, r, i)[0] - r["hr"])[::STRIDE]
            out.append(np.where(np.isnan(res), 0.0, res))
        return np.concatenate(out)

    def fit(self, starts=None):
        """starts: (p_d, tau_w) initial values; None means G_X0."""
        free = self.free[:self.n_g]
        if starts is None:
            starts = [(p, t) for p in (P_D_STARTS if "p_d" in free else [None])
                      for t in (TAU_W_STARTS if "tau_w" in free else [None])]
        best = None
        for p_d, tau_w in starts:
            g0 = dict(zip(GLOBALS, G_X0))
            g0.update({n: v for n, v in (("p_d", p_d), ("tau_w", tau_w)) if v is not None})
            x0 = [g0[n] for n in self.free[:self.n_g]] + [100.0] * len(self.rides)
            lo = [G_LO[GLOBALS.index(n)] for n in self.free[:self.n_g]] + [40.0] * len(self.rides)
            hi = [G_HI[GLOBALS.index(n)] for n in self.free[:self.n_g]] + [220.0] * len(self.rides)
            sparse = dict(jac_sparsity=self._sparsity()) if len(x0) > 1 else {}
            sol = least_squares(self.residuals, x0, bounds=(lo, hi), x_scale="jac", **sparse)
            if best is None or sol.cost < best.cost:
                best = sol
        self.sol = best
        return best

    def _sparsity(self):
        n = [len(r["hr"][::STRIDE]) for r in self.rides]
        J = np.zeros((sum(n), self.n_g + len(self.rides)), bool)
        J[:, :self.n_g] = True
        r0 = 0
        for i, m in enumerate(n):
            J[r0:r0 + m, self.n_g + i] = True
            r0 += m
        return J


def cross_validate(rides, dates, free):
    """Held-out predictions per ride: (baseline refit, baseline from the N_NEAR training
    rides nearest in date)."""
    fit_pred, near_pred = {}, {}
    for fold in range(N_FOLDS):
        test = [i for i in range(len(rides)) if i % N_FOLDS == fold]
        train = [i for i in range(len(rides)) if i not in test]
        m = Model([rides[i] for i in train], free)
        m.fit()
        g, h_train = m.full(m.sol.x)
        mt = Model([rides[i] for i in test], globals_=g)
        mt.fit()
        for j, i in enumerate(test):
            fit_pred[i] = mt.ride_hr(mt.sol.x, rides[i], j)[0]
            near = np.argsort([abs((dates[t] - dates[i]).days) for t in train])[:N_NEAR]
            h = np.zeros(len(test))
            h[j] = np.mean(h_train[near])
            near_pred[i] = mt.ride_hr(h, rides[i], j)[0]
    return fit_pred, near_pred


def rmse(rides, preds):
    e = np.concatenate([scored(rides[i], preds[i]) for i in range(len(rides))])
    return np.sqrt(np.mean(e ** 2))


def steady(g, h, watts):
    """Steady-state HR at constant power (cadence at CAD_REF)."""
    P = watts / 100.0
    return h + g["k"] * P + g["d"] * g["tau_w"] * max(0.0, P - g["p_d"])


def reported(g, h):
    hr = {w: steady(g, h, w) for w in REPORT_W}
    rise = hr[250] - hr[200]
    return {**{f"HR_{w}": v for w, v in hr.items()}, "rise": rise, "fast": g["k"] * 0.5 / rise if rise else np.nan}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rides-dir", default="rides")
    ap.add_argument("--days", type=int, default=DAYS)
    ap.add_argument("--no-cadence", action="store_true", help=f"drop the cadence term (W per rpm above {CAD_REF:.0f})")
    ap.add_argument("--cad-form", choices=CAD_FORMS, default="linear", help="shape of the cadence term")
    ap.add_argument("--no-slow", action="store_true", help="switch off the slow stage (d = 0)")
    ap.add_argument("--threshold", action="store_true", help="fit P_d, the power below which the slow stage doesn't build")
    ap.add_argument("--boot", type=int, default=30)
    ap.add_argument("--plot-rides", help="held-out HR predictions for every ride")
    ap.add_argument("--plot-power-hr", help="steady-state HR against power")
    args = ap.parse_args()

    Model.cad_form = args.cad_form
    free = [n for n in GLOBALS if not (n in ("c_cad", "c_cad2") and args.no_cadence)
            and not (n == "c_cad2" and args.cad_form != "quad")
            and not (args.no_slow and n in ("d", "p_d", "tau_w"))
            and not (n == "p_d" and not args.threshold)]
    if args.no_slow:
        G_X0[GLOBALS.index("d")] = 0.0
    sel = recent_rides(args.rides_dir, args.days)
    rides = [load(p) for p, _ in sel]
    dates = [d for _, d in sel]
    print(f"{len(rides)} rides in {args.rides_dir}/ since {dates[0].date()}; free: {', '.join(free)}")

    m = Model(rides, free)
    m.fit()
    g, h = m.full(m.sol.x)
    rng = np.random.default_rng(0)
    boot = []
    for _ in range(args.boot):
        mb = Model([rides[i] for i in rng.choice(len(rides), len(rides))], free)
        mb.fit(starts=[(g["p_d"], g["tau_w"])])
        gb, hb = mb.full(mb.sol.x)
        boot.append((gb, np.median(hb)))
    sd = lambda fn: np.std([fn(gb, hb) for gb, hb in boot]) if boot else 0.0

    print(f"\nparameters (± sd over {args.boot} bootstrap resamples of rides; P in units of 100 W):")
    for n in free:
        print(f"  {n:6s} {g[n]:10.4f} ± {sd(lambda gb, hb: gb[n]):.4f}")
    print(f"  h_ride median {np.median(h):.1f}, range {h.min():.1f}-{h.max():.1f}, sd {h.std():.1f} bpm")
    rep = reported(g, np.median(h))
    print("\nsteady state at the median baseline:")
    for key, v in rep.items():
        print(f"  {key:7s} {v:8.2f} ± {sd(lambda gb, hb: reported(gb, hb)[key]):.2f}")

    if "c_cad" in free:
        print(f"\ncadence cost, watts-equivalent relative to {CAD_REF:.0f} rpm ({Model.cad_form}):")
        for c in (60, 70, 90, 100):
            cw = lambda gb, hb: float(cadence_watts(gb, c, Model.cad_form))
            print(f"  {c:3d} rpm  {cw(g, 0):+6.1f} ± {sd(cw):.1f} W")

    fit_pred, near_pred = cross_validate(rides, dates, free)
    print(f"\n{N_FOLDS}-fold cross-validation over rides (held-out HR RMSE, bpm):")
    print(f"  baseline refit           {rmse(rides, fit_pred):.2f}")
    print(f"  baseline predicted       {rmse(rides, near_pred):.2f}   (mean of the {N_NEAR} nearest-in-date training rides)")

    if args.plot_rides:
        plot_rides(args.plot_rides, rides, dates, fit_pred, near_pred)
    if args.plot_power_hr:
        plot_power_hr(args.plot_power_hr, rides, g, h, boot)


def _mpl():
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    plt.rcParams.update({"font.size": 9})
    return plt


def plot_rides(path, rides, dates, fit_pred, near_pred):
    plt = _mpl()
    n = len(rides)
    cols = 3
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(12, 2.0 * rows), squeeze=False)
    for i, ax in enumerate(axes.flat):
        if i >= n:
            ax.axis("off")
            continue
        r = rides[i]
        tm = r["t"] / 60
        ax2 = ax.twinx()
        w = np.convolve(r["w"], np.ones(30) / 30, mode="same")
        ax2.fill_between(tm, w, color="#d8d6cf", lw=0, zorder=0)
        ax2.set_ylim(0, max(450, w.max() * 1.05))
        ax2.set_yticks([])
        ax.set_zorder(ax2.get_zorder() + 1)
        ax.patch.set_visible(False)
        ax.plot(tm, r["hr"], color="#1c1b18", lw=0.8, label="measured")
        ax.plot(tm, near_pred[i], color="#8a5cd1", lw=1.1, label="baseline predicted")
        ax.plot(tm, fit_pred[i], color="#2a78d6", lw=1.1, ls="--", label="baseline refit")
        e = np.sqrt(np.mean(scored(r, near_pred[i]) ** 2))
        ax.set_title(f"{dates[i]:%b %d}  RMSE {e:.1f}", fontsize=9, loc="left")
        ax.set_ylim(90, 185)
    axes.flat[0].legend(loc="lower right", fontsize=7, frameon=False)
    fig.supxlabel("minutes")
    fig.supylabel("heart rate (bpm); grey: 30-s power")
    fig.tight_layout()
    fig.savefig(path, dpi=130)


def plot_power_hr(path, rides, g, h, boot):
    plt = _mpl()
    W = np.linspace(100, 300, 60)  # beyond ~300 W is extrapolation (and not steady)
    fig, ax = plt.subplots(figsize=(5, 4))
    hm = np.median(h)
    band = np.array([[steady(gb, hb, w) for w in W] for gb, hb in boot]) if boot else None
    if band is not None:
        ax.fill_between(W, *np.percentile(band, [16, 84], axis=0), color="#2a78d6", alpha=0.2, lw=0)
    ax.plot(W, [steady(g, hm, w) for w in W], color="#2a78d6", lw=2, label=f"steady state at {CAD_REF:.0f} rpm, median baseline")
    for q in (10, 90):
        hq = np.percentile(h, q)
        ax.plot(W, [steady(g, hq, w) for w in W], color="#2a78d6", lw=1, ls=":")
    ax.set(xlabel="power (W)", ylabel="steady-state HR (bpm)")
    ax.legend(frameon=False, fontsize=8, title="dotted: 10th / 90th pct ride baseline", title_fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=150)


if __name__ == "__main__":
    main()
