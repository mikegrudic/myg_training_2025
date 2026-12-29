"""Python twin of source/GapModel.mc. Keep the two in sync: this is where the
algorithm is tested and tuned, since Monkey C can only be exercised in the
Connect IQ simulator.

Grade-adjusted distance is accumulated as sum(f(grade) * dd); GAP speed is that
divided by timer time. Grade is a least-squares slope of altitude vs distance
over a trailing distance window. A lap pressed on gentle ground (the last
KEEP_WINDOW_M fitted within +-KEEP_GRADE %) keeps the points before the press,
so a short lap such as a stride has a grade from its start. Otherwise the
window never reaches back past the press, so repeats don't mix in the
turnaround or the jog back down: altitude from the first SETTLE_SEC of the lap
is ignored, since barometric lag carries the turnaround into it, and distance
covered before the window spans MIN_SPAN_M is held, then credited at its net
climb from the press once the window spans MIN_SPAN_M. A second faster than MAX_SPEED
is a GPS jump: that second is left out entirely, from GAP and from the
altitude-vs-distance points the grade is fitted on.

Run GAP accumulates everything credited to any lap. Distance still pending
when a lap ends goes to the run at the last known grade.
"""

# Garmin's GAP factor on a 1%-grade grid from G0. Fit to the per-second GAP
# speed an Enduro 3 records (undocumented FIT record field 140, mm/s) over 137
# runs: per-1%-bin medians of GAP speed / speed on steady-grade seconds,
# smoothed by a spline weighted by each bin's bootstrap-over-runs standard
# error, and tabulated over the range of the bins (fit_garmin_curve.py
# regenerates it). Past +14 %, too few steady seconds to bin: garmin() rises by
# TAIL_SLOPE per % up to CAP and is flat beyond, fitted to each run's total GAP
# distance. factor() extrapolates any table linearly. This is the default curve
# here; the watch uses the road and trail tables that ../update_curves.py
# writes to gap_curves.py and ../source/GapCurves.mc.
G0 = -24.0
F = [
    1.0335, 1.0119, 0.9920, 0.9739, 0.9575, 0.9428, 0.9300, 0.9188, 0.9094, 0.9018,
    0.8959, 0.8919, 0.8895, 0.8890, 0.8902, 0.8932, 0.8980, 0.9046, 0.9130, 0.9232,
    0.9352, 0.9489, 0.9642, 0.9809, 0.9991, 1.0203, 1.0459, 1.0753, 1.1076, 1.1433,
    1.1878, 1.2403, 1.3027, 1.3777, 1.4659, 1.5595, 1.6493, 1.7299, 1.7968,
]
TAIL_SLOPE = 0.1014  # factor per % grade above the table
CAP = 25.0  # % grade past which Garmin's factor stops rising


def factor(grade_pct, f=F, g0=G0):
    """Linear interpolation on table f (1 %-grade grid from g0), linear extrapolation past its ends."""
    u = grade_pct - g0
    n = len(f)
    if u <= 0:
        return f[0] + (f[1] - f[0]) * u
    if u >= n - 1:
        return f[n - 1] + (f[n - 1] - f[n - 2]) * (u - (n - 1))
    i = int(u)
    return f[i] + (f[i + 1] - f[i]) * (u - i)


def garmin(grade_pct):
    """Garmin's factor: the table, its first segment carried on downhill, and the fitted tail uphill (see F)."""
    g1 = G0 + len(F) - 1
    if grade_pct > g1:
        return F[-1] + TAIL_SLOPE * (min(grade_pct, CAP) - g1)
    return factor(grade_pct)


class GapModel:
    GRADE_WINDOW_M = 30.0
    MIN_SPAN_M = 21.0
    SETTLE_SEC = 10.0
    MIN_STEP_M = 1.0  # don't stack grade samples while standing still
    MAX_GRADE = 40.0
    MAX_SPEED = 12.5  # m/s, faster than any runner
    ROLL_SEC = 30.0
    BUF = 64  # > KEEP_WINDOW_M / MIN_STEP_M
    ROLL_BUF = 128  # > ROLL_SEC at 1 Hz
    # A lap pressed on gentle ground (no turnaround to keep out) keeps the grade points before the press: the last
    # KEEP_WINDOW_M, spanning at least KEEP_SPAN_M, fitted within +-KEEP_GRADE %.
    KEEP_GRADE = 2.0
    KEEP_WINDOW_M = 60.0
    KEEP_SPAN_M = 40.0

    def __init__(self, grade_window_m=None, min_span_m=None, roll_sec=None, settle_sec=None, curve=F, curve_g0=G0,
                 keep_grade=None):
        self.curve, self.curve_g0 = curve, curve_g0  # grade-factor table, as for factor()
        if keep_grade is not None:  # negative: never keep
            self.KEEP_GRADE = keep_grade
        if grade_window_m is not None:
            self.GRADE_WINDOW_M = grade_window_m
        if min_span_m is not None:
            self.MIN_SPAN_M = min_span_m
        if roll_sec is not None:
            self.ROLL_SEC = roll_sec
        if settle_sec is not None:
            self.SETTLE_SEC = settle_sec
        self.buf_d = [0.0] * self.BUF
        self.buf_a = [0.0] * self.BUF
        self.roll_t = [0.0] * self.ROLL_BUF
        self.roll_e = [0.0] * self.ROLL_BUF
        self.reset()

    def reset(self):
        self.has_last = False
        self.last_t = 0
        self.last_d = 0.0
        self.last_a = 0.0
        self.skip_d = 0.0  # distance and climb left out by the jump check
        self.skip_a = 0.0
        self.run_t = 0.0
        self.run_e = 0.0
        self.last_grade = None
        self.pend_t = 0.0
        self.pend_d = 0.0
        self.buf_head = 0  # index of the next write
        self.buf_n = 0
        self.lap()

    def lap(self):
        if self.pend_t > 0:
            g = 0.0 if self.last_grade is None else self.last_grade
            self.run_t += self.pend_t
            self.run_e += self.pend_d * factor(g, self.curve, self.curve_g0)
        self.lap_t = 0.0
        self.lap_e = 0.0
        self.pend_t = 0.0
        self.pend_d = 0.0
        self.roll_head = 0
        self.roll_n = 0
        # where the lap starts, for the net climb of the distance held at its start
        self.press_d = self.last_d - self.skip_d if self.has_last else None
        self.press_a = self.last_a - self.skip_a if self.has_last else None
        g = None
        if self.buf_n > 0:
            g = self._slope(self.buf_d[(self.buf_head - 1) % self.BUF], self.KEEP_WINDOW_M, self.KEEP_SPAN_M)
        if g is not None and abs(g) <= self.KEEP_GRADE:
            self.since_lap = self.SETTLE_SEC  # nothing to settle: points go on from the press
            return
        self.since_lap = 0.0
        self.grade = None
        self.buf_head = 0
        self.buf_n = 0

    def update(self, timer_ms, dist, alt):
        if timer_ms is None or dist is None or alt is None:
            return
        if not self.has_last:
            self.has_last = True
            self.last_t, self.last_d, self.last_a = timer_ms, dist, alt
            self.press_d, self.press_a = dist, alt
            return
        dt = (timer_ms - self.last_t) / 1000.0
        dd = max(dist - self.last_d, 0.0)
        da = alt - self.last_a
        self.last_t, self.last_d, self.last_a = timer_ms, dist, alt
        if dt <= 0:
            return  # timer stopped
        self.since_lap += dt
        if dd > self.MAX_SPEED * dt:
            self.skip_d += dd
            self.skip_a += da
            return
        dist -= self.skip_d
        alt -= self.skip_a

        if self.since_lap >= self.SETTLE_SEC:
            newest = self.buf_d[(self.buf_head - 1) % self.BUF]
            if self.buf_n == 0 or dist - newest >= self.MIN_STEP_M:
                self._push(dist, alt)

        g = self._fit_grade(dist)
        if g is None:
            self.pend_t += dt
            self.pend_d += dd
            return
        self.grade = g
        self.last_grade = g
        t = self.pend_t + dt
        e = dd * factor(g, self.curve, self.curve_g0)
        if self.pend_d > 0:
            e += self.pend_d * factor(self._held_grade(dist, alt, g), self.curve, self.curve_g0)
        self.pend_t = 0.0
        self.pend_d = 0.0
        self.lap_t += t
        self.lap_e += e
        self.run_t += t
        self.run_e += e
        self.roll_t[self.roll_head] = t
        self.roll_e[self.roll_head] = e
        self.roll_head = (self.roll_head + 1) % self.ROLL_BUF
        self.roll_n = min(self.roll_n + 1, self.ROLL_BUF)

    def _held_grade(self, dist, alt, g):
        """Grade to credit the distance held at the lap's start at: its net climb from the press, which spans the
        whole held stretch (the first estimate covers only its far end); g if the press is unknown or too near."""
        if self.press_d is None or dist - self.press_d < self.MIN_SPAN_M:
            return g
        net = 100.0 * (alt - self.press_a) / (dist - self.press_d)
        return max(-self.MAX_GRADE, min(self.MAX_GRADE, net))

    def _push(self, d, a):
        self.buf_d[self.buf_head] = d
        self.buf_a[self.buf_head] = a
        self.buf_head = (self.buf_head + 1) % self.BUF
        self.buf_n = min(self.buf_n + 1, self.BUF)

    def _fit_grade(self, dnow):
        return self._slope(dnow, self.GRADE_WINDOW_M, self.MIN_SPAN_M)

    def _slope(self, dnow, window_m, min_span_m):
        """Grade (%) fitted to the points within window_m before dnow, or None if they span less than min_span_m."""
        lo = dnow - window_m
        n = 0
        sd = sa = 0.0
        dmin = dnow
        for k in range(self.buf_n):
            i = (self.buf_head - 1 - k) % self.BUF
            d = self.buf_d[i]
            if d < lo:
                break
            n += 1
            sd += d
            sa += self.buf_a[i]
            dmin = d
        if n < 3 or dnow - dmin < min_span_m:
            return None
        md, ma = sd / n, sa / n
        sdd = sda = 0.0
        for k in range(n):
            i = (self.buf_head - 1 - k) % self.BUF
            x = self.buf_d[i] - md
            sdd += x * x
            sda += x * (self.buf_a[i] - ma)
        g = 100.0 * sda / sdd
        return max(-self.MAX_GRADE, min(self.MAX_GRADE, g))

    def lap_speed(self):
        """Lap GAP as a flat-equivalent speed (m/s), or None before the first grade estimate."""
        return self.lap_e / self.lap_t if self.lap_t > 0 else None

    def run_speed(self):
        return self.run_e / self.run_t if self.run_t > 0 else None

    def roll_speed(self):
        t = e = 0.0
        for k in range(self.roll_n):
            i = (self.roll_head - 1 - k) % self.ROLL_BUF
            t += self.roll_t[i]
            e += self.roll_e[i]
            if t >= self.ROLL_SEC:
                break
        return e / t if t > 0 else None
