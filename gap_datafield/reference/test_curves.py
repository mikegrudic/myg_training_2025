"""Checks, without the Connect IQ SDK, that the curve tables in ../source/GapCurves.mc
equal the Python twin's (gap_curves.py) and equal mikes_app's GradeCurve on the grid.

    ~/code/mikes-app/.venv/bin/python reference/test_curves.py    (or pytest)
"""

import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import update_curves as uc  # noqa: E402
from gap_model import factor  # noqa: E402

TABLES = HERE.parent.parent / "gap_tables"
CUSTOM = {"road": TABLES / "mike_road_GAP_table.dat", "trail": TABLES / "mike_trail_GAP_table.dat"}
ROUND = 0.5e-5 + 1e-12  # half a unit in the last written digit (FMT)


def parse_mc(text):
    g0 = float(re.search(r"const CURVE_G0 = (\S+);", text).group(1))
    tab = {m[0]: [float(x) for x in m[1].split(",")] for m in re.findall(r"const (\w+_F) = \[(.*?)\];", text, re.S)}
    return g0, tab["ROAD_F"], tab["TRAIL_F"]


def parse_py(text):
    ns = {}
    exec(text, ns)
    return ns["G0"], ns["ROAD"], ns["TRAIL"]


def check_pair(mc_text, py_text):
    """GapCurves.mc and gap_curves.py hold the same numbers on the same grid; returns (road, trail)."""
    g0, road, trail = parse_mc(mc_text)
    assert (g0, road, trail) == parse_py(py_text)
    assert g0 == uc.G0 and len(road) == len(trail) == len(uc.GRID)
    return np.array(road), np.array(trail)


def test_built_files_agree():
    check_pair(uc.MC_OUT.read_text(), uc.PY_OUT.read_text())


def test_generated_tables_match_gradecurve():
    curves = uc.grade_curves()
    assert curves is not None, "needs mikes_app.core.curves"
    for road_spec, trail_spec in ((CUSTOM["road"], CUSTOM["trail"]), ("garmin", "garmin")):
        tables = {"road": uc.tabulate(str(road_spec), "road"), "trail": uc.tabulate(str(trail_spec), "trail")}
        road, trail = check_pair(uc.render_mc(tables), uc.render_py(tables))
        for spec, f in ((road_spec, road), (trail_spec, trail)):
            want = curves.GradeCurve.load(spec)(uc.GRID)
            err = np.max(np.abs(f - want))
            assert err <= ROUND, (spec, err)
            # The twin reads the table back exactly on the grid.
            assert all(factor(g, list(f), uc.G0) == x for g, x in zip(uc.GRID, f))


def test_off_grid_and_past_the_ends():
    """Linear between grid points, and the end segment continued past +-40 % (not held)."""
    f = list(uc.tabulate(str(CUSTOM["trail"]), "trail")[0])
    assert np.isclose(factor(10.25, f, uc.G0), 0.75 * f[50] + 0.25 * f[51])
    assert np.isclose(factor(45.0, f, uc.G0), f[-1] + 5 * (f[-1] - f[-2]))
    assert np.isclose(factor(-43.0, f, uc.G0), f[0] - 3 * (f[1] - f[0]))


def test_grid_resolution():
    """Between grid points: exact (to rounding) within a fitted 1 %-grid table's own grades. Past them
    GradeCurve follows Strava's table, whose ~0.4 %-spaced nodes the 1 % grid smooths over; that error
    is printed, not checked."""
    curves = uc.grade_curves()
    fine = np.arange(uc.G0, -uc.G0 + 1e-9, 0.05)
    for spec in (*CUSTOM.values(), "garmin", "strava"):
        curve = curves.GradeCurve.load(spec)
        rel = np.abs(np.interp(fine, uc.GRID, uc.tabulate(str(spec))[0]) / curve(fine) - 1)
        lo, hi = curve.support
        inside = (fine >= lo) & (fine <= hi)
        print(f"{Path(str(spec)).name}: max relative error between grid points {rel[inside].max():.1e} "
              f"within {lo:g}..{hi:g} %, {rel[~inside].max() if (~inside).any() else 0:.1e} outside")
        if spec != "strava":  # Strava's own grid isn't 1 %
            assert rel[inside].max() < 1e-5, (spec, rel[inside].max())


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
