#!/usr/bin/env python3
"""Put road and trail grade-adjustment curves into the GAP data fields.

Writes source/GapCurves.mc (built into the watch fields) and
reference/gap_curves.py (the same numbers, for the Python twin): each curve
tabulated on a 1 %-grade grid over the grades the model can produce. A curve is
evaluated as mikes_app's GradeCurve does, so the fields, the planner and the
route finder agree: linear within a fitted table, and past its own grades along
Strava's curve scaled to meet it at each end.

    PY=~/code/mikes-app/.venv/bin/python
    $PY update_curves.py                  # both from the app's current curves (profile "me")
    $PY update_curves.py --road FILE      # road only; the trail table stays as it is
    $PY update_curves.py --trail app --profile me

--road and --trail each take a table file (first two columns grade % and
factor, '#' comments), "app" for the profile's current curve of that surface,
or a built-in curve: garmin (what the fields used before), strava, minetti.
Reading the app's curves needs its venv; files and built-ins need only numpy
and the mikes-app checkout (garmin needs neither).
"""

import argparse
import importlib.util
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
MC_OUT = HERE / "source" / "GapCurves.mc"
PY_OUT = HERE / "reference" / "gap_curves.py"
APP_SRC = Path.home() / "code" / "mikes-app" / "src"
APP_PYTHON = "~/code/mikes-app/.venv/bin/python"

G0 = -40  # GapModel clamps grade to +-MAX_GRADE = 40 %
GRID = np.arange(G0, -G0 + 1.0)
SURFACES = ("road", "trail")
FMT = "%.5f"

sys.path.insert(0, str(HERE / "reference"))
import gap_model  # noqa: E402  (Garmin's curve, as the fields had it built in)


def grade_curves():
    """mikes_app.core.curves, from the installed package or the checkout; None if neither imports."""
    try:
        import mikes_app.core.curves as curves
    except ImportError:
        sys.path.insert(0, str(APP_SRC))
        try:
            import mikes_app.core.curves as curves
        except ImportError:
            return None
    return curves


def app_curve(profile, surface):
    """The profile's current curve for this surface, and a description of it."""
    try:
        from mikes_app.store.curves import get_current, load_curve
        from mikes_app.store.fs import DEFAULT_ROOT
    except ImportError as e:
        sys.exit(f"Reading the app's current {surface} curve needs mikes_app with its dependencies ({e}).\n"
                 f"Run this with {APP_PYTHON}, or give --road and --trail as table files or garmin.")
    root = Path(os.environ.get("MIKES_APP_HOME") or DEFAULT_ROOT).expanduser()
    try:
        cid = get_current(root, profile)[surface]
        curve = load_curve(root, profile, cid)
    except (LookupError, ValueError) as e:
        sys.exit(f"app data {root}, profile {profile!r}: {e}")
    return curve, f"app profile {profile}, current {surface} curve {curve.name or cid!r} ({cid})"


def tabulate(spec, surface="road", profile="me"):
    """(factors on GRID, description) for a --road/--trail value."""
    if spec == "garmin":
        desc = f"garmin (built in): grades -24..14 %, held from +{gap_model.CAP:g} %, linear below -24 %"
        return np.array([gap_model.garmin(g) for g in GRID]), desc
    curves = grade_curves()
    if curves is None:
        sys.exit(f"--{surface} {spec}: evaluating a curve needs mikes_app.core.curves ({APP_SRC}) and numpy.\n"
                 f"Run this with {APP_PYTHON}, or use garmin.")
    if spec == "app":
        curve, desc = app_curve(profile, surface)
    elif spec in curves.BUILTINS:
        curve, desc = curves.GradeCurve.load(spec), f"{spec} (built in)"
    else:
        path = Path(spec).expanduser()
        if not path.is_file():
            sys.exit(f"--{surface}: no such file: {spec}")
        curve, desc = curves.GradeCurve.load(path), path.name
    lo, hi = curve.support
    desc += f": grades {lo:.4g}..{hi:.4g} %"
    if curve.builtin is None:
        desc += ", past them Strava's curve scaled to meet the table"
    elif curve.builtin != "minetti":
        desc += ", linear past them"
    f = np.asarray(curve(GRID), dtype=float)
    if not np.all(np.isfinite(f)) or np.any(f <= 0):
        sys.exit(f"--{surface} {spec}: factor not positive somewhere in {G0}..{-G0} %")
    return f, desc


def existing():
    """{surface: (factors, description)} from the current reference/gap_curves.py, if it is on GRID."""
    if not PY_OUT.is_file():
        return {}
    spec = importlib.util.spec_from_file_location("gap_curves_current", PY_OUT)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    if m.G0 != G0 or len(m.ROAD) != len(GRID) or len(m.TRAIL) != len(GRID):
        return {}
    return {"road": (np.array(m.ROAD), m.ROAD_SOURCE), "trail": (np.array(m.TRAIL), m.TRAIL_SOURCE)}


def rows(f):
    return "\n".join("    " + ", ".join(FMT % x for x in f[i:i + 10]) + "," for i in range(0, len(f), 10))


def render_mc(tables):
    (road, road_src), (trail, trail_src) = tables["road"], tables["trail"]
    return f"""// Generated by update_curves.py; do not edit.
// Grade-adjustment factor (time per meter relative to flat) on a 1%-grade grid
// starting at CURVE_G0. GapField uses TRAIL_F in a trail-run activity profile
// and ROAD_F otherwise.
// road:  {road_src}
// trail: {trail_src}

const CURVE_G0 = {float(G0)};
const ROAD_F = [
{rows(road)[:-1]}
];
const TRAIL_F = [
{rows(trail)[:-1]}
];
"""


def render_py(tables):
    (road, road_src), (trail, trail_src) = tables["road"], tables["trail"]
    return f'''"""Generated by ../update_curves.py; do not edit. The tables in ../source/GapCurves.mc:
grade-adjustment factor on a 1 %-grade grid starting at G0."""

G0 = {float(G0)}
ROAD_SOURCE = {road_src!r}
ROAD = [
{rows(road)}
]
TRAIL_SOURCE = {trail_src!r}
TRAIL = [
{rows(trail)}
]
'''


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--road", help="table file, app, garmin, strava or minetti")
    ap.add_argument("--trail", help="table file, app, garmin, strava or minetti")
    ap.add_argument("--profile", default="me", help="mikes_app profile for 'app' (default: me)")
    args = ap.parse_args(argv)
    specs = {"road": args.road, "trail": args.trail}
    if args.road is None and args.trail is None:
        specs = {"road": "app", "trail": "app"}

    old = existing()
    tables, changed = {}, {}
    for s in SURFACES:
        if specs[s] is not None:
            tables[s] = tabulate(specs[s], s, args.profile)
            changed[s] = True
        elif s in old:
            tables[s] = old[s]
            changed[s] = False
        else:
            tables[s] = tabulate("garmin", s)
            changed[s] = True
    MC_OUT.write_text(render_mc(tables))
    PY_OUT.write_text(render_py(tables))

    show = [-20, -10, 0, 10, 20]
    for s in SURFACES:
        f, desc = tables[s]
        print(f"{s:5s} ({'updated' if changed[s] else 'unchanged'}): {desc}")
        print("       factor at " + ", ".join(f"{g:+d}%: {f[g - G0]:.3f}" for g in show))
    print(f"Tabulated {G0}..{-G0} % in 1 % steps ({len(GRID)} values per surface) in "
          f"{MC_OUT.relative_to(HERE)} and {PY_OUT.relative_to(HERE)}.")
    print("Next: ./build.sh, then copy bin/Gap_lap.prg, Gap_run.prg and Gap_roll.prg to GARMIN/APPS/\n"
          "on the watch, replacing the old ones (README: Build and install). Grade doesn't use the curves.")


if __name__ == "__main__":
    main()
