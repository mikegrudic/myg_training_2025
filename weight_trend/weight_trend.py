#!/usr/bin/env python3
"""Garmin weigh-ins: sync them to a CSV, plot them, and fit a quadratic trend with intrinsic scatter over a window.

    weight_trend.py                                   # sync, then fit the last 90 days
    weight_trend.py --days 365 --kg
    weight_trend.py --from 2026-06-01 --to 2026-12-01 --no-sync --show

Model: w(t) = a + b (t - t0) + c (t - t0)^2 + e, e ~ N(0, s^2), t in weeks, t0 the window's midpoint, so b is the
slope there. Garmin gives no per-weigh-in error, so s is the whole scatter about the trend (scale error plus water and
gut contents), and the maximum-likelihood fit is least squares. s is estimated as sqrt(RSS / (n - 3)) (REML), with
error s / sqrt(2 (n - 3)); a, b, c have covariance s^2 (X^T X)^-1. Day-to-day deviations are correlated (a salty
dinner lasts days), so with daily weigh-ins the errors on a, b, c are lower bounds.

At the window's end it gives the rate b + 2c (t - t0) and, from every weigh-in up to then, the level: a Kalman filter
on weigh-in = level + water + noise, the level a random walk, the water an Ornstein-Uhlenbeck deviation, the noise
white, their sizes fitted by maximum likelihood (see weight_trend_model.md). The forecast --forecast-days later is
the level now, its error grown by the random walk. Extending the quadratic, or any trend, forecast worse on past
data: a trend rarely lasted a month. Past forecasts, from every week of the history against the weigh-ins then logged
within TOL_DAYS of the horizon, check the model's errors.

Sync needs the garmin_personal_api package (Mike's App's environment has it) and a Personal API key: --api-key-file
(by default Mike's App's key, if there), else GARMIN_PERSONAL_API_KEY, else the package's default key file. The
first sync reaches back to --since; later ones re-read the last OVERLAP_DAYS, so edits and deletions there show up.
"""

import argparse
import csv
import sys
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import numpy as np

DATA_DIR = Path.home() / "garmin_weight"
APP_KEY = Path.home() / "mikes-app-data/profiles/me/secrets/garmin_api_key"
OVERLAP_DAYS = 14
CHUNK_DAYS = 365  # longest range per request
LB_PER_KG = 2.2046226218
FIELDS = ("calendar_date", "time_utc", "weight_kg", "source", "id")
TOL_DAYS = 3  # a past forecast is checked against weigh-ins this close to its horizon
WARMUP_DAYS = 30  # past forecasts start this long after the first weigh-in


# ---------------------------------------------------------------- storage

def load(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(newline="") as f:
        return [dict(r, weight_kg=float(r["weight_kg"])) for r in csv.DictReader(f)]


def save(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="") as f:
        w = csv.DictWriter(f, FIELDS)
        w.writeheader()
        w.writerows(sorted(rows, key=lambda r: r["time_utc"]))
    tmp.replace(path)


# ---------------------------------------------------------------- Garmin

def _ms(x) -> datetime:
    return datetime.fromtimestamp(x / 1000, UTC)


def parse(obj) -> list[dict]:
    """Weigh-ins anywhere in a weight-service response: every dict with a numeric ``weight`` and a time
    (``timestampGMT`` or ``date``, epoch ms). Weights over 1000 are grams. A weigh-in listed twice (as a day's
    latest and among all of its weigh-ins) is kept once."""
    out = {}

    def take(d):
        ts = d.get("timestampGMT") or d.get("date")
        if not isinstance(ts, (int, float)):
            return
        local = _ms(d["date"]) if isinstance(d.get("date"), (int, float)) else _ms(ts)  # local wall time as UTC
        kg = float(d["weight"]) / (1000 if d["weight"] > 1000 else 1)
        key = str(d.get("samplePk") or int(ts))
        out[key] = {"calendar_date": d.get("calendarDate") or local.date().isoformat(),
                    "time_utc": _ms(ts).isoformat(timespec="seconds"), "weight_kg": round(kg, 4),
                    "source": d.get("sourceType") or "", "id": key}

    def walk(x):
        if isinstance(x, dict):
            if isinstance(x.get("weight"), (int, float)):
                take(x)
            for v in x.values():
                walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)

    walk(obj)
    return list(out.values())


def sync(path: Path, since: date, key_file: Path | None, token_cache: Path) -> list[dict]:
    from garmin_personal_api import GarminPersonalApiClient, PersonalApiAuthenticator
    from garmin_personal_api.api_keys import resolve_api_key

    rows = load(path)
    start = since
    if rows:
        start = date.fromisoformat(max(r["calendar_date"] for r in rows)) - timedelta(days=OVERLAP_DAYS)
    end = date.today()
    key = resolve_api_key(key_file=key_file)
    token_cache.parent.mkdir(parents=True, exist_ok=True)
    with PersonalApiAuthenticator(bearer_token_cache_file=token_cache) as auth:
        token = auth.obtain_token(key)
    fetched = []
    with GarminPersonalApiClient(token.access_token) as client:
        a = start
        while a <= end:
            b = min(a + timedelta(days=CHUNK_DAYS - 1), end)
            print(f"fetching {a} to {b}", file=sys.stderr)
            fetched += parse(client.get_weight_measurements(a, b))
            a = b + timedelta(days=1)
    kept = [r for r in rows if r["calendar_date"] < start.isoformat()]  # the re-read days are replaced whole
    merged = {r["id"]: r for r in kept + fetched}
    rows = list(merged.values())
    save(path, rows)
    print(f"{len(fetched)} weigh-ins from {start} on; {len(rows)} in {path}", file=sys.stderr)
    return rows


# ---------------------------------------------------------------- fit

def fit_quadratic(t, w):
    """Least squares of w on 1, t, t^2 with intrinsic scatter s. Returns (theta, cov, s, s_err)."""
    n = len(t)
    if n < 5:
        raise SystemExit(f"{n} weigh-ins in the window; need at least 5")
    X = np.c_[np.ones(n), t, t**2]
    theta, *_ = np.linalg.lstsq(X, w, rcond=None)
    dof = n - 3
    s = np.sqrt(np.sum((w - X @ theta) ** 2) / dof)
    cov = s**2 * np.linalg.inv(X.T @ X)
    return theta, cov, s, s / np.sqrt(2 * dof)


def trend_at(theta, cov, t):
    """The trend and its 1σ error at times t (weeks from t0)."""
    X = np.c_[np.ones_like(t), t, t**2]
    return X @ theta, np.sqrt(np.einsum("ij,jk,ik->i", X, cov, X))


def rate_at(theta, cov, t):
    """The trend's slope (per week) and its 1σ error at time t (weeks from t0)."""
    g = np.array([0.0, 1.0, 2.0 * t])
    return float(g @ theta), float(np.sqrt(g @ cov @ g))


# ---------------------------------------------------------------- level (Kalman filter)

def kalman(t, y, p):
    """Filter the weigh-ins y at times t (days, sorted) under p = (q, r, v, tau): a weigh-in is level + water + noise,
    the level a random walk (variance q per day), the water an Ornstein-Uhlenbeck deviation (variance v, time tau),
    the noise white (variance r). Returns (log-likelihood of y[1:], filtered states after each weigh-in as rows of
    L, u, P_LL, P_Lu, P_uu)."""
    q, r, v, tau = p
    L, u, a, b, c = y[0], 0.0, 1e4, 0.0, v  # a diffuse level: the first weigh-in only sets it
    ll, out, t_prev = 0.0, np.empty((len(t), 5)), t[0]
    for k, (tk, yk) in enumerate(zip(t, y)):
        dt = tk - t_prev
        t_prev = tk
        phi = np.exp(-dt / tau)
        u, a, b, c = phi * u, a + q * dt, phi * b, phi * phi * c + v * (1 - phi * phi)
        h0, h1 = a + b, b + c  # P H^T, H = (1, 1)
        S = h0 + h1 + r
        e = yk - L - u
        if k:
            ll -= 0.5 * (np.log(2 * np.pi * S) + e * e / S)
        k0, k1 = h0 / S, h1 / S
        L, u, a, b, c = L + k0 * e, u + k1 * e, a - k0 * h0, b - k0 * h1, c - k1 * h1
        out[k] = L, u, a, b, c
    return ll, out


def fit_level_model(t, y):
    """Maximum-likelihood (q, r, v, tau) for ``kalman``, best of a few starts."""
    from scipy.optimize import minimize

    s2 = np.var(np.diff(y)) / 2  # rough scale of the scatter
    best = None
    for p0 in ([0.05 * s2, 0.5 * s2, 0.5 * s2, 3.0], [0.01 * s2, 0.3 * s2, s2, 7.0], [0.1 * s2, s2, 0.1 * s2, 1.5]):
        m = minimize(lambda lp: -kalman(t, y, np.exp(lp))[0], np.log(p0), method="Nelder-Mead",
                     options=dict(maxiter=4000, xatol=1e-5, fatol=1e-6))
        if best is None or m.fun < best.fun:
            best = m
    return np.exp(best.x)


def level_at(t, states, p, when):
    """(level, its sd) at each time in ``when``, from the weigh-ins up to it: the last filtered state, the level's
    variance grown by q per day since; nan before the first weigh-in."""
    k = np.searchsorted(t, when, side="right") - 1
    ok = k >= 0
    L = np.where(ok, states[np.maximum(k, 0), 0], np.nan)
    var = np.where(ok, states[np.maximum(k, 0), 2] + p[0] * (when - t[np.maximum(k, 0)]), np.nan)
    return L, np.sqrt(var)


def water_at(t, states, p, when):
    """(water, its sd) at each time in ``when``, from the weigh-ins up to it: the last filtered water decayed by
    phi = exp(-D / tau) over the D days since, its variance relaxing to v; nan before the first weigh-in."""
    q, r, v, tau = p
    k = np.searchsorted(t, when, side="right") - 1
    ok = k >= 0
    km = np.maximum(k, 0)
    phi = np.exp(-np.where(ok, when - t[km], 0.0) / tau)
    u = np.where(ok, phi * states[km, 1], np.nan)
    var = np.where(ok, phi**2 * states[km, 4] + v * (1 - phi**2), np.nan)
    return u, np.sqrt(var)


def weighin_forecast(t, states, p, t_from, t_to):
    """(mean, sd) of a single weigh-in at times ``t_to`` (>= t_from), from the weigh-ins up to ``t_from``: the level
    plus what is left of the filtered water, phi = exp(-D / tau) over the D days since the last weigh-in."""
    q, r, v, tau = p
    k = np.searchsorted(t, t_from, side="right") - 1
    L, u, a, b, c = states[k]
    D = np.asarray(t_to) - t[k]
    phi = np.exp(-D / tau)
    var = a + q * D + phi**2 * c + 2 * phi * b + v * (1 - phi**2) + r
    return L + phi * u, np.sqrt(var)


def backtest(t, y, states, p, horizon, step=7.0):
    """Past forecasts made every ``step`` days from the filter, against the weigh-ins after it within TOL_DAYS of
    ``horizon`` days later: (errors, the errors in units of their forecast sd, the number of forecast dates)."""
    errs, z, n = [], [], 0
    for te in np.arange(t[0] + WARMUP_DAYS, t[-1] - horizon - TOL_DAYS, step):
        q = (np.abs(t - (te + horizon)) <= TOL_DAYS) & (t > te)
        if not q.any():
            continue
        mean, sd = weighin_forecast(t, states, p, te, t[q])
        errs += list(y[q] - mean)
        z += list((y[q] - mean) / sd)
        n += 1
    return np.array(errs), np.array(z), n


# ---------------------------------------------------------------- main

def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--data", type=Path, default=DATA_DIR / "weights.csv", help="weigh-in CSV (default %(default)s)")
    p.add_argument("--no-sync", action="store_true", help="use the CSV as it is")
    p.add_argument("--since", type=date.fromisoformat, default=date(2010, 1, 1),
                   help="how far back the first sync reaches (default %(default)s)")
    p.add_argument("--api-key-file", type=Path, default=APP_KEY if APP_KEY.exists() else None)
    p.add_argument("--from", dest="lo", type=date.fromisoformat, help="window start, YYYY-MM-DD")
    p.add_argument("--to", dest="hi", type=date.fromisoformat, help="window end (default today)")
    p.add_argument("--days", type=int, default=90, help="window length when --from is not given (default 90)")
    p.add_argument("--forecast-days", type=int, default=30, help="forecast this far past the window (default 30)")
    p.add_argument("--kg", action="store_true", help="kilograms (default pounds)")
    p.add_argument("--out", type=Path, default=DATA_DIR / "weight_trend.pdf")
    p.add_argument("--show", action="store_true", help="also open the plot in a window")
    a = p.parse_args(argv)

    rows = load(a.data) if a.no_sync else sync(a.data, a.since, a.api_key_file, a.data.parent / "bearer_token.json")
    if not rows:
        raise SystemExit(f"no weigh-ins in {a.data}")
    hi = a.hi or date.today()
    lo = a.lo or hi - timedelta(days=a.days - 1)
    unit, scale = ("kg", 1.0) if a.kg else ("lb", LB_PER_KG)

    when = np.array([datetime.fromisoformat(r["time_utc"]) for r in rows])
    days = np.array([date.fromisoformat(r["calendar_date"]) for r in rows])
    w = np.array([r["weight_kg"] for r in rows]) * scale
    inside = (days >= lo) & (days <= hi)
    t0 = datetime.combine(lo, datetime.min.time(), UTC) + (hi - lo + timedelta(days=1)) / 2
    weeks = lambda x: np.array([(d - t0).total_seconds() for d in np.atleast_1d(x)]) / (7 * 86400)
    theta, cov, s, s_err = fit_quadratic(weeks(when[inside]), w[inside])
    err = np.sqrt(np.diag(cov))
    t_end = weeks(datetime.combine(hi + timedelta(days=1), datetime.min.time(), UTC))[0]
    rate, rate_err = rate_at(theta, cov, t_end)
    fc_day = hi + timedelta(days=a.forecast_days)
    tdays = np.array([d.timestamp() for d in when]) / 86400
    o = np.argsort(tdays)
    o = o[days[o] <= hi]  # the filter sees nothing past the window, by local date as the quadratic
    if len(o) < 10:
        raise SystemExit(f"{len(o)} weigh-ins up to {hi}; the level model needs at least 10")
    tk, yk = tdays[o], w[o]
    end_days = max(t0.timestamp() / 86400 + 7 * t_end, tk[-1])
    par = fit_level_model(tk, yk)
    _, states = kalman(tk, yk, par)
    (fc,), (fc_lsd,) = level_at(tk, states, par, np.array([end_days]))
    (water_now,), (water_sd,) = water_at(tk, states, par, np.array([end_days]))
    fc_sd = np.sqrt(fc_lsd**2 + par[0] * a.forecast_days)  # the level's sd at the forecast date
    fc_mean1, fc_one = weighin_forecast(tk, states, par, end_days, end_days + a.forecast_days)
    errs, z, n_fc = backtest(tk, yk, states, par, a.forecast_days)

    lines = [f"n = {inside.sum()} weigh-ins, {lo} to {hi}",
             f"at {t0.date()}: {theta[0]:.2f} ± {err[0]:.2f} {unit}",
             f"linear b: {theta[1]:+.3f} ± {err[1]:.3f} {unit}/week",
             f"quadratic c: {theta[2]:+.4f} ± {err[2]:.4f} {unit}/week²",
             f"scatter s: {s:.2f} ± {s_err:.2f} {unit}",
             "",
             f"rate on {hi}: {rate:+.3f} ± {rate_err:.3f} {unit}/week",
             "  (± too small: scatter is correlated",
             "   from day to day)",
             "",
             f"level on {hi}: {fc:.1f} ± {fc_lsd:.1f} {unit}",
             f"water on {hi}: {water_now:+.1f} ± {water_sd:.1f} {unit}",
             f"forecast {fc_day}: {fc:.1f} {unit}",
             f"  ± {fc_sd:.1f} level, ± {fc_one:.1f} one weigh-in"]
    if n_fc:
        lines += [f"past forecasts: {np.sqrt(np.mean(errs**2)):.1f} {unit} RMS,",
                  f"  {np.sqrt(np.mean(z**2)):.2f}× the model's σ",
                  f"  ({len(errs)} weigh-ins, {n_fc} forecast dates)"]
    lines += ["",
              f"level model: drifts {np.sqrt(30 * par[0]):.1f} {unit} per 30 d,",
              f"  water {np.sqrt(par[2]):.1f} {unit} fading over {par[3]:.1f} d,",
              f"  scale scatter {np.sqrt(par[1]):.1f} {unit}"]
    print("\n".join(lines))

    import matplotlib

    # Labels hold ± and σ, which LaTeX rejects; without LaTeX, Computer Modern isn't an installed font.
    matplotlib.rcParams.update({"text.usetex": False, "font.serif": ["DejaVu Serif"]})
    if not a.show:
        matplotlib.use("Agg")
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt

    pad = max(timedelta(days=7), (hi - lo) / 5)
    view = (days >= lo - pad) & (days <= hi + pad)
    fig = plt.figure(figsize=(8.5, 6.6), layout="constrained")
    gs = fig.add_gridspec(2, 2, width_ratios=(1.2, 1), height_ratios=(3, 1))
    ax, side = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[:, 1])
    axw = fig.add_subplot(gs[1, 0], sharex=ax)
    side.axis("off")
    ax.set_box_aspect(1)
    axw.set_box_aspect(1 / 3)
    ax.tick_params(labelbottom=False)
    ax.plot(when[view & ~inside], w[view & ~inside], "o", ms=3, color="0.7", label="outside the window")
    ax.plot(when[inside], w[inside], "o", ms=3.5, color="k", label="weigh-ins")
    tt = np.linspace(weeks(datetime.combine(lo, datetime.min.time(), UTC))[0], t_end, 200)
    mean, sd = trend_at(theta, cov, tt)
    x = [t0 + timedelta(weeks=float(v)) for v in tt]
    ax.plot(x, mean, color="C3", lw=1.5, label="quadratic trend")
    ax.fill_between(x, mean - sd, mean + sd, color="C3", alpha=0.3, lw=0, label="trend ±1σ")
    ax.plot(x, mean - s, ":", x, mean + s, ":", color="C3", lw=1)
    ax.plot([], [], ":", color="C3", label="± scatter s")
    on = lambda g: [datetime.fromtimestamp(x * 86400, UTC) for x in g]
    grid = np.arange(datetime.combine(lo, datetime.min.time(), UTC).timestamp() / 86400, end_days + 1e-6, 0.25)
    lv, lsd = level_at(tk, states, par, grid)  # as known on each day
    ax.plot(on(grid), lv, color="C2", lw=1.5, label="level (Kalman filter)")
    ax.fill_between(on(grid), lv - lsd, lv + lsd, color="C2", alpha=0.3, lw=0, label="level ±1σ")
    ahead = np.linspace(0, a.forecast_days, 50)
    sd = np.sqrt(fc_lsd**2 + par[0] * ahead)
    ax.plot(on(end_days + ahead), np.full_like(ahead, fc), "--", color="C2", lw=1.2, label="forecast")
    ax.fill_between(on(end_days + ahead), fc - sd, fc + sd, color="C2", alpha=0.15, lw=0)
    ax.errorbar(on([end_days + a.forecast_days]), [fc_mean1], yerr=[fc_one], fmt="s", ms=4, color="C2", capsize=3,
                label="one weigh-in, ±1σ")
    wu, wsd = water_at(tk, states, par, grid)
    mine = days[o] >= lo  # the window's weigh-ins, in the filter's order
    axw.axhline(0, color="0.6", lw=0.8)
    axw.plot(on(tk[mine]), yk[mine] - states[mine, 0], "o", ms=2.5, color="0.55", label="weigh-in − level")
    axw.plot(on(grid), wu, color="C0", lw=1.2, label="water (Kalman filter)")
    axw.fill_between(on(grid), wu - wsd, wu + wsd, color="C0", alpha=0.3, lw=0, label="water ±1σ")
    axw.set_ylabel(f"water ({unit})")
    side.text(0, 0.56, "\n".join(lines[:1] + [""] + lines[1:]), transform=side.transAxes, va="top", ha="left",
              family="monospace", fontsize=8.5)
    ax.set_ylabel(f"weight ({unit})")
    handles, labels = ax.get_legend_handles_labels()
    hw, lw_ = axw.get_legend_handles_labels()
    side.legend(handles + hw, labels + lw_, loc="upper left", fontsize=8.5, frameon=False)
    dates = mdates.AutoDateLocator(maxticks=6)
    axw.xaxis.set_major_locator(dates)
    axw.xaxis.set_major_formatter(mdates.ConciseDateFormatter(dates))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out)
    print(f"plot: {a.out}", file=sys.stderr)
    if a.show:
        plt.show()


if __name__ == "__main__":
    main()
