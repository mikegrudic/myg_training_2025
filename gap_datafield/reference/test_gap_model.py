"""Checks of gap_model.GapModel on synthetic climbs.

    python reference/test_gap_model.py    (or pytest)
"""

from gap_model import GapModel, factor

SPEED = 3.0  # m/s
GRADE = 10.0  # %


def climb(n=300, jump_at=None, jump_m=0.0):
    """(timer_ms, distance, altitude) at 1 Hz up a steady climb, with distance jumping by jump_m at jump_at."""
    out = []
    for k in range(n):
        d = SPEED * k + (jump_m if jump_at is not None and k >= jump_at else 0.0)
        out.append((1000 * k, 1000.0 + d, 100.0 + SPEED * k * GRADE / 100))
    return out


def replay(samples, at):
    """{k: (lap, roll, run, grade)} after each update index k in at."""
    m = GapModel()
    got = {}
    for k, (t, d, a) in enumerate(samples):
        m.update(t, d, a)
        if k in at:
            got[k] = (m.lap_speed(), m.roll_speed(), m.run_speed(), m.grade)
    return got


def rel(a, b):
    return abs(a / b - 1)


def test_distance_jump_dropped():
    """A GPS distance jump faster than any runner is left out of GAP and of the grade fit."""
    at = {165, 175, 299}
    clean = replay(climb(), at)
    jumped = replay(climb(jump_at=150, jump_m=40.0), at)
    for k in at:
        for name, c, j in zip(("lap", "roll", "run"), clean[k][:3], jumped[k][:3]):
            assert rel(j, c) < 2e-3, (k, name, j, c)
    assert abs(jumped[175][3] - GRADE) < 0.2, jumped[175][3]


def test_fast_running_kept():
    """A 10 m/s second is plausible and counts."""
    at = {200}
    steady = replay(climb(), at)
    surge = replay(climb(jump_at=150, jump_m=7.0), at)  # one second at 10 m/s
    assert surge[200][0] > steady[200][0] * 1.005, (surge[200][0], steady[200][0])


def flat_then(grade, n_before=60, n_after=20, speed=SPEED):
    """1 Hz samples: n_before s on a steady grade, a lap press, then n_after s at 5 m/s on the same grade."""
    out, d = [], 1000.0
    for k in range(n_before + n_after):
        d += speed if k < n_before else 5.0
        out.append((1000 * k, d, 100.0 + (d - 1000.0) * grade / 100))
    return out, n_before


def lap_after(samples, press, at):
    m = GapModel()
    for k, (t, d, a) in enumerate(samples):
        if k == press:
            m.lap()
        m.update(t, d, a)
        if k == at:
            return m.lap_speed(), m.grade
    return None, None


def test_gentle_lap_keeps_its_grade():
    """A lap pressed on flat ground has a GAP from its first second, at the curve's flat-ground factor."""
    samples, press = flat_then(0.0)
    lap, grade = lap_after(samples, press, press + 2)
    assert lap is not None and abs(lap / (5.0 * factor(0.0)) - 1) < 1e-6, lap
    assert abs(grade) < 1e-6, grade


def test_steep_lap_starts_afresh():
    """A lap pressed on a climb (a repeat's turnaround) waits for its own grade points, as before."""
    samples, press = flat_then(GRADE)
    lap, grade = lap_after(samples, press, press + 5)
    assert lap is None and grade is None, (lap, grade)



def test_held_start_credited_at_its_net_climb():
    """A repeat pressed at the bottom of a hill that steepens: the distance held while the first grade estimate
    forms (it covers only the held stretch's far end) is credited at the stretch's net climb from the press."""
    out, d, a = [], 1000.0, 100.0
    for k in range(80):  # down at -10 %, pressing the lap at k = 40
        if k == 40:
            press = len(out)
        g = -10.0 if k < 40 else (4.0 if k < 47 else 16.0)  # up: 21 m at +4 %, then +16 %
        d += SPEED
        a += SPEED * g / 100
        out.append((1000 * k, d, a, g))
    m = GapModel()
    for k, (t, dd, aa, _) in enumerate(out):
        if k == press:
            m.lap()
        m.update(t, dd, aa)
    # each second at its own grade, the step into the press's sample included
    truth = sum(SPEED * factor(g) for *_, g in out[press:]) / (len(out) - press)
    assert rel(m.lap_speed(), truth) < 0.015, (m.lap_speed(), truth)

if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
