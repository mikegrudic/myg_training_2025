"""Cumulative elevation gain for the year from Garmin Connect, outdoor on-foot activities only.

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

# Garmin typeKeys for outdoor activities on foot; treadmill, stairs, and indoor types are deliberately absent.
FOOT_TYPES = {
    "running", "trail_running", "street_running", "track_running", "ultra_run", "obstacle_run",
    "hiking", "walking", "casual_walking", "speed_walking", "rucking", "mountaineering", "snow_shoe_ws",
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


def is_outdoor_on_foot(a: dict) -> bool:
    # Requiring a GPS start also drops manual entries and indoor recordings mislabeled as outdoor types.
    return a["activityType"]["typeKey"] in FOOT_TYPES and a.get("startLatitude") is not None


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
            (a for a in fetch_activities(client, args.year) if is_outdoor_on_foot(a)),
            key=lambda a: a["startTimeLocal"],
        )

    per_m = 1 / M_PER_UNIT[units]
    karman = KARMAN_M * per_m
    times = [datetime.fromisoformat(a["startTimeLocal"]) for a in acts]
    cum, total = [], 0.0
    for a in acts:
        total += (a.get("elevationGain") or 0) * per_m  # Garmin reports meters
        cum.append(total)

    print(f"{args.year}: {len(acts)} outdoor on-foot activities, {total:,.0f} {units} gain")
    if total >= karman:
        print(f"Past the Kármán line by {total - karman:,.0f} {units}")
    else:
        print(f"{karman - total:,.0f} {units} short of the Kármán line ({karman:,.0f} {units})")
        days_left = (date(args.year, 12, 31) - date.today()).days + 1
        if 0 < days_left <= 366:
            print(f"Needs {(karman - total) / days_left * 7:,.0f} {units}/week through Dec 31")

    # Step curve from Jan 1 at zero through the last activity, held flat to today (or year end).
    year_start, year_end = datetime(args.year, 1, 1), datetime(args.year + 1, 1, 1)
    x = [year_start] + times + [min(datetime.now(), year_end)]
    y = [0.0] + cum + [total]

    label = r"K\'arm\'an line (100 km)" if plt.rcParams["text.usetex"] else "Kármán line (100 km)"

    fig, ax = plt.subplots(figsize=(5, 5))
    ax.set_box_aspect(1)
    ax.step(x, y, where="post", color="k", lw=1.5)
    ax.axhline(karman, ls="--", lw=1.2, color="#52514e")
    ax.text(year_start, karman, " " + label, va="bottom", ha="left", color="#52514e")
    ax.plot(x[-1], total, "o", ms=4, color="k")
    ax.annotate(f"{total / 1000:.0f}k {units}", (x[-1], total), xytext=(-6, 6), textcoords="offset points",
                ha="right", va="bottom", color="#0b0b0b")

    ax.set_xlim(year_start, year_end)
    ax.set_ylim(0, max(total, karman) * 1.1)
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v / 1000:.0f}k"))
    ax.set_ylabel(f"Cumulative elevation gain ({units})")
    ax.grid(axis="y", color="#e1e0d9", lw=0.6)
    ax.set_axisbelow(True)

    fig.tight_layout()
    fig.savefig(out)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
