"""Cumulative elevation gain for the year from Garmin Connect, by sport, outdoor total, and overall total.

Plots cumulative gain vs date against the Kármán line (100 km, the edge of space).

Setup:
    pip install garmin-connect-personal-api-python matplotlib
    Create a Personal API key at https://connect.garmin.com/app/settings/personalApiToken and
    either export it as GARMIN_PERSONAL_API_KEY or save it to ~/.config/garmin/connect-personal-api-key.

Usage:
    python elevation_gain_year.py [--year 2026] [--units ft|m] [--out elevation_gain_2026.pdf]

Units default to the measurement system in your Garmin profile.
"""

import argparse
import sys
from datetime import date, datetime

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from garmin_personal_api import GarminPersonalApiClient, PersonalApiAuthenticator, resolve_api_key
from garmin_personal_api.errors import GarminPersonalApiError
from matplotlib.ticker import FuncFormatter

KARMAN_M = 100_000
M_PER_UNIT = {"m": 1.0, "ft": 0.3048}

# Garmin typeKeys for outdoor activities under your own power. Treadmill, stairs, indoor cycling, and e-bikes are
# deliberately absent.
OUTDOOR = {
    "On foot": {
        "running", "trail_running", "street_running", "track_running", "ultra_run", "obstacle_run",
        "hiking", "walking", "casual_walking", "speed_walking", "rucking", "mountaineering", "snow_shoe_ws",
    },
    "Cycling (Outdoor)": {
        "cycling", "road_biking", "gravel_cycling", "mountain_biking", "cyclocross", "track_cycling",
        "recumbent_cycling", "hand_cycling", "bmx",
    },
}
VIRTUAL = {"virtual_ride"}  # simulated gain (Zwift etc.), kept as its own curve
STYLE = {  # name: (color, linewidth)
    "On foot": ("#2a78d6", 1.2),
    "Cycling (Outdoor)": ("#eb6834", 1.2),
    "Cycling (Virtual)": ("#1baf7a", 1.2),
    "Outdoor total": ("#898781", 1.5),
    "Total": ("k", 1.5),
}


def connect() -> GarminPersonalApiClient:
    try:
        key = resolve_api_key()
    except GarminPersonalApiError as e:
        sys.exit(f"{e}\nCreate a key at https://connect.garmin.com/app/settings/personalApiToken")
    with PersonalApiAuthenticator() as auth:
        token = auth.obtain_token(key)
    return GarminPersonalApiClient(token.access_token)


def profile_units(client: GarminPersonalApiClient) -> str:
    profile = client.get_user_profile_settings()
    system = profile.get("measurementSystem") if isinstance(profile, dict) else None
    return "m" if system == "metric" else "ft"


def fetch_activities(client: GarminPersonalApiClient, year: int) -> list[dict]:
    start, end = date(year, 1, 1), min(date(year, 12, 31), date.today())
    acts, seen = [], set()
    while True:
        page = client.search_activities(start=len(acts), limit=100, start_date=start, end_date=end)
        new = [a for a in page if a["activityId"] not in seen] if isinstance(page, list) else []
        if not new:
            return acts
        seen.update(a["activityId"] for a in new)
        acts += new


def sport_of(a: dict) -> str | None:
    t = a["activityType"]["typeKey"]
    if t in VIRTUAL:
        return "Cycling (Virtual)"
    # Requiring a GPS start also drops manual entries and indoor recordings mislabeled as outdoor types.
    if a.get("startLatitude") is None:
        return None
    return next((name for name, types in OUTDOOR.items() if t in types), None)


def cumulative(acts: list[dict], per_m: float) -> tuple[list[datetime], list[float]]:
    times, cum, total = [], [], 0.0
    for a in acts:
        total += (a.get("elevationGain") or 0) * per_m  # Garmin reports meters
        times.append(datetime.fromisoformat(a["startTimeLocal"]))
        cum.append(total)
    return times, cum


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--year", type=int, default=date.today().year)
    ap.add_argument("--units", choices=["ft", "m"], help="default: from your Garmin profile")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    out = args.out or f"elevation_gain_{args.year}.pdf"

    with connect() as client:
        units = args.units or profile_units(client)
        acts = sorted(
            (a for a in fetch_activities(client, args.year) if sport_of(a)),
            key=lambda a: a["startTimeLocal"],
        )

    per_m = 1 / M_PER_UNIT[units]
    karman = KARMAN_M * per_m
    groups = {name: [a for a in acts if sport_of(a) == name] for name in [*OUTDOOR, "Cycling (Virtual)"]}
    groups["Outdoor total"] = [a for a in acts if sport_of(a) in OUTDOOR]
    groups["Total"] = acts
    series = {name: cumulative(g, per_m) for name, g in groups.items()}

    days_left = (date(args.year, 12, 31) - date.today()).days + 1
    for name, (_, cum) in series.items():
        total = cum[-1] if cum else 0.0
        line = f"{name}: {len(groups[name])} activities, {total:,.0f} {units}"
        if total >= karman:
            line += f", past the Kármán line by {total - karman:,.0f}"
        else:
            line += f", {karman - total:,.0f} short of the Kármán line"
            if 0 < days_left <= 366:
                line += f" ({(karman - total) / days_left * 7:,.0f} {units}/week through Dec 31)"
        print(line)

    # Step curves from Jan 1 at zero through the last activity, held flat to today (or year end).
    year_start, year_end = datetime(args.year, 1, 1), datetime(args.year + 1, 1, 1)
    now = min(datetime.now(), year_end)
    label = r"K\'arm\'an line (100 km)" if plt.rcParams["text.usetex"] else "Kármán line (100 km)"

    fig, ax = plt.subplots(figsize=(5, 5))
    ax.set_box_aspect(1)
    ax.axhline(karman, ls="--", lw=1.2, color="#52514e")
    ax.text(year_start, karman, " " + label, va="bottom", ha="left", color="#52514e")
    top = karman
    for name, (times, cum) in series.items():
        total = cum[-1] if cum else 0.0
        top = max(top, total)
        x, y = [year_start] + times + [now], [0.0] + cum + [total]
        color, lw = STYLE[name]
        ax.step(x, y, where="post", color=color, lw=lw, label=f"{name} ({total / 1000:.0f}k)")
        ax.plot(x[-1], total, "o", ms=4, color=color)

    ax.set_xlim(year_start, year_end)
    ax.set_ylim(0, top * 1.1)
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v / 1000:.0f}k"))
    ax.set_ylabel(f"Cumulative elevation gain ({units})")
    ax.grid(axis="y", color="#e1e0d9", lw=0.6)
    ax.set_axisbelow(True)
    # Legend reads top to bottom in the same order the curves end.
    finals = [cum[-1] if cum else 0.0 for _, cum in series.values()]
    entries = sorted(zip(finals, *ax.get_legend_handles_labels()), key=lambda e: -e[0])
    ax.legend([h for _, h, _ in entries], [l for _, _, l in entries], loc="upper left")

    fig.tight_layout()
    fig.savefig(out)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
