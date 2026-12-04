"""Cycling power curve (best power vs duration) from the rides synced into rides/: all time, last 6 and 3 months.

Usage: python power_curve.py [--ftp WATTS] [--kernel box|exp]
--kernel box (default) is the usual mean-max curve: best flat average over each duration.
--kernel exp takes, for each time constant tau, the peak of the exponentially weighted moving average.
Without --ftp, FTP is estimated from the last 3 months as max(95% of best 20 min, best 60 min) of the box curve.
"""

import argparse
import csv
import json
import os
from datetime import date, timedelta
from pathlib import Path

import fitparse
import matplotlib.pyplot as plt
import numpy as np
from numba import njit
from matplotlib.ticker import FuncFormatter

from fitfile_parsing import CACHE_DIR, fitfile_to_data
from garmin_sync import sync_rides

# label: (days back or None for all, color, linewidth). Drawn widest first so coincident stretches show as nested
# stripes instead of one curve hiding another.
WINDOWS = {
    "Last 3 months": (91, "#eb6834", 3.5),
    "Last 6 months": (183, "#2a78d6", 2.2),
    "All time": (None, "k", 1.0),
}
TICKS = {1: "1s", 5: "5s", 15: "15s", 60: "1m", 300: "5m", 1200: "20m", 3600: "1h", 7200: "2h", 14400: "4h"}
KEY_DURATIONS = {
    5: "5s", 15: "15s", 30: "30s", 60: "1m", 120: "2m", 300: "5m",
    600: "10m", 1200: "20m", 1800: "30m", 3600: "1h", 5400: "90m", 7200: "2h",
}
SPORT_CACHE = CACHE_DIR / "session_sport.json"
ACTIVITY_URL = "https://connect.garmin.com/modern/activity/{}"


def ride_files(root: str = "rides") -> list[Path]:
    """One file per activity ID; rides/ holds some identical copies like '<id>_ACTIVITY 2.fit'."""
    by_id = {}
    for p in sorted(Path(root).rglob("*_ACTIVITY*.fit"), key=lambda p: len(p.name)):
        by_id.setdefault(p.name.split("_")[0], p)
    return list(by_id.values())


def session_sports(paths: list[Path]) -> dict[Path, str | None]:
    """Sport from each file's session message, cached by mtime since a full parse takes ~0.5 s per file."""
    try:
        cache = json.loads(SPORT_CACHE.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        cache = {}
    out = {}
    for p in paths:
        key, mtime = str(p), os.path.getmtime(p)
        if cache.get(key, {}).get("mtime") != mtime:
            session = next(fitparse.FitFile(key).get_messages("session"), None)
            cache[key] = {"mtime": mtime, "sport": session.get_value("sport") if session else None}
        out[p] = cache[key]["sport"]
    CACHE_DIR.mkdir(exist_ok=True)
    SPORT_CACHE.write_text(json.dumps(cache))
    return out


def power_on_1s_grid(path: Path) -> tuple[np.datetime64, np.ndarray]:
    """Start time and power on a 1 s grid; paused seconds count as 0 W so efforts don't splice across pauses."""
    d, _ = fitfile_to_data(str(path))
    ts = np.asarray(d["timestamp"], dtype="datetime64[s]")
    offsets = (ts - ts[0]).astype(int)
    grid = np.zeros(offsets[-1] + 1)
    grid[offsets] = np.nan_to_num(d["power"].astype(float))
    return ts[0], grid


def mean_max(power: np.ndarray, durations: np.ndarray) -> np.ndarray:
    """Best average power over each duration (NaN where the ride is shorter than it)."""
    c = np.concatenate([[0.0], np.cumsum(power)])
    out = np.full(len(durations), np.nan)
    for i, d in enumerate(durations):
        if d <= len(power):
            out[i] = np.max(c[d:] - c[:-d]) / d
    return out


@njit(cache=True)
def _ewma_peak(power: np.ndarray, alpha: float) -> float:
    y, peak = 0.0, 0.0  # starts from 0 W before the ride
    for x in power:
        y += alpha * (x - y)
        peak = max(peak, y)
    return peak


def ewma_max(power: np.ndarray, taus: np.ndarray) -> np.ndarray:
    """Peak exponentially weighted moving average for each time constant (s), exact for 1 s samples."""
    return np.array([_ewma_peak(power, 1.0 - np.exp(-1.0 / tau)) for tau in taus])


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ftp", type=float, help="FTP in watts for the right axis (default: estimated)")
    ap.add_argument("--kernel", choices=["box", "exp"], default="box", help="averaging kernel (default: box)")
    args = ap.parse_args()
    exp = args.kernel == "exp"
    stem = "power_curve_exp" if exp else "power_curve"

    try:
        sync_rides()
    except Exception as e:
        print(f"Skipping Garmin sync: {e}")

    paths = ride_files()
    sports = session_sports(paths)
    # rides/ is not guaranteed to hold only rides; running power would dwarf cycling power.
    for p, s in sports.items():
        if s != "cycling":
            print(f"Skipping {p}: sport is {s}")
    ride_paths = [p for p in paths if sports[p] == "cycling"]
    rides = [power_on_1s_grid(p) for p in ride_paths]
    ride_ids = [p.name.split("_")[0] for p in ride_paths]

    longest = max(len(p) for _, p in rides)
    durations = np.unique(np.concatenate([np.logspace(0, np.log10(longest), 300).astype(int), list(KEY_DURATIONS)]))
    curves = np.array([(ewma_max if exp else mean_max)(p, durations) for _, p in rides])
    starts = np.array([s for s, _ in rides])
    since = lambda days: np.ones(len(rides), bool) if days is None else starts >= np.datetime64(date.today() - timedelta(days))

    bests, counts = {}, {}
    for label, (days, _, _) in WINDOWS.items():
        keep = since(days)
        bests[label] = np.fmax.reduce(curves[keep], axis=0)  # stays NaN past the longest ride in the window
        counts[label] = keep.sum()
    at = lambda label, d: bests[label][np.searchsorted(durations, d)]

    def best_ride(label: str, d: int) -> str | None:
        """Activity ID of the ride that set the window's best at duration d."""
        col = np.where(since(WINDOWS[label][0]), curves[:, np.searchsorted(durations, d)], np.nan)
        return None if np.all(np.isnan(col)) else ride_ids[np.nanargmax(col)]

    if args.ftp:
        ftp = args.ftp
    else:
        recent = [p for (_, p), k in zip(rides, since(WINDOWS["Last 3 months"][0])) if k]
        p20, p60 = np.fmax.reduce(np.array([mean_max(p, np.array([1200, 3600])) for p in recent]), axis=0)
        ftp = np.nanmax([0.95 * p20, p60])
        print(f"Estimated FTP {ftp:.0f} W (pass --ftp to override)")

    # Table: watts per window, plus the all-time best as % of FTP.
    cols = list(WINDOWS)[::-1]
    print(f"{'':>8s}" + "".join(f"{c:>15s}" for c in cols) + f"{'% FTP':>8s}")
    print(f"{'rides':>8s}" + "".join(f"{counts[c]:>15d}" for c in cols))
    with open(f"{stem}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["tau" if exp else "duration", "seconds"] + [f"{c.lower().replace(' ', '_')}_W" for c in cols]
                   + [f"all_time_pct_of_ftp_{ftp:.0f}W", "all_time_ride"])
        for d, name in KEY_DURATIONS.items():
            if d > longest:
                continue
            watts = [at(c, d) for c in cols]
            pct = 100 * at("All time", d) / ftp
            w.writerow([name, d] + [f"{x:.0f}" if np.isfinite(x) else "" for x in watts]
                       + [f"{pct:.0f}", ACTIVITY_URL.format(best_ride("All time", d))])
            cells = "".join(f"{x:>13.0f} W" if np.isfinite(x) else f"{'-':>15s}" for x in watts)
            print(f"{name:>8s}" + cells + f"{pct:>7.0f}%")
    print(f"Wrote {stem}.csv")

    fig, ax = plt.subplots(figsize=(5, 5))
    ax.set_box_aspect(1)
    for label, (_, color, lw) in WINDOWS.items():
        ax.plot(durations, bests[label], color=color, lw=lw, label=label)
        # Clickable point at each key duration, linking to the ride that set it. Matplotlib's PDF backend only
        # links text, so an invisible glyph over the marker carries the URL.
        for d in KEY_DURATIONS:
            ride = best_ride(label, d) if d <= longest else None
            if ride is None:
                continue
            ax.plot(d, at(label, d), "o", ms=4, color=color, zorder=3)
            ax.text(d, at(label, d), "O", alpha=0, ha="center", va="center", fontsize=12,
                    url=ACTIVITY_URL.format(ride))

    # Naive fixed-work-capacity model P = work / t for comparison, fit to the last 3 months in log P (the curve's
    # durations are log-spaced, so each decade of duration counts equally): log work = mean(log(P t)).
    ref = bests["Last 3 months"]
    ok = np.isfinite(ref)
    work = np.exp(np.mean(np.log(ref[ok] * durations[ok])))
    ax.plot(durations, work / durations, color="#6b6a64", lw=1.2, ls="--",
            label=f"Power = work / time, {work / 1e3:.0f} kJ")

    ax.set_xscale("log")
    ticks = [t for t in TICKS if t <= longest]
    ax.set_xticks(ticks, [TICKS[t] for t in ticks])
    ax.minorticks_off()
    ax.set_xlim(1, longest)
    ax.set_ylim(0, 1.05 * np.nanmax(bests["All time"]))
    tau = r"$\tau$" if plt.rcParams["text.usetex"] else "τ"
    ax.set_xlabel(f"Time constant {tau}" if exp else "Duration")
    ax.set_ylabel("Peak exponentially weighted power (W)" if exp else "Best average power (W)")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f}"))
    ax.tick_params(axis="y", which="both", right=False)  # the right side belongs to the % FTP axis
    pct = ax.secondary_yaxis("right", functions=(lambda w: 100 * w / ftp, lambda p: p * ftp / 100))
    pct.set_ylabel(f"\\% of FTP ({ftp:.0f} W)" if plt.rcParams["text.usetex"] else f"% of FTP ({ftp:.0f} W)")
    pct.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f}"))
    ax.grid(color="#e1e0d9", lw=0.6)
    ax.set_axisbelow(True)
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles[::-1], labels[::-1], loc="lower left")

    fig.tight_layout()
    fig.savefig(f"{stem}.pdf")
    print(f"Wrote {stem}.pdf")

    # The same curves as work = power * duration, where the fixed-work model is a horizontal line.
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.set_box_aspect(1)
    for label, (_, color, lw) in WINDOWS.items():
        ax.plot(durations, bests[label] * durations / 1e3, color=color, lw=lw, label=label)
        for d in KEY_DURATIONS:
            ride = best_ride(label, d) if d <= longest else None
            if ride is None:
                continue
            ax.plot(d, at(label, d) * d / 1e3, "o", ms=4, color=color, zorder=3)
            ax.text(d, at(label, d) * d / 1e3, "O", alpha=0, ha="center", va="center", fontsize=12,
                    url=ACTIVITY_URL.format(ride))
    ax.axhline(work / 1e3, color="#6b6a64", lw=1.2, ls="--", label=f"Work = {work / 1e3:.0f} kJ at any duration")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks(ticks, [TICKS[t] for t in ticks])
    ax.minorticks_off()
    ax.set_xlim(1, longest)
    ax.set_xlabel(f"Time constant {tau}" if exp else "Duration")
    ax.set_ylabel("Peak weighted power x time constant (kJ)" if exp else "Work at best average power (kJ)")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.grid(color="#e1e0d9", lw=0.6)
    ax.set_axisbelow(True)
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles[::-1], labels[::-1], loc="upper left")
    fig.tight_layout()
    fig.savefig(f"{stem}_work.pdf")
    print(f"Wrote {stem}_work.pdf")


if __name__ == "__main__":
    main()
