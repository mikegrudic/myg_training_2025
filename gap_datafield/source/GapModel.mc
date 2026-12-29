// Mirror of reference/gap_model.py, which is where this algorithm is tested
// and tuned. Change both together.
//
// Grade-adjusted distance is accumulated as sum(f(grade) * dd); GAP speed is
// that divided by timer time. Grade is a least-squares slope of altitude vs
// distance over a trailing distance window. A lap pressed on gentle ground (the
// last KEEP_WINDOW_M fitted within +-KEEP_GRADE %) keeps the points before the
// press, so a short lap such as a stride has a grade from its start. Otherwise
// the window never reaches back past the press, so repeats don't mix in the
// turnaround: altitude from the first SETTLE_SEC of the lap is ignored, since
// barometric lag carries the turnaround into it, and distance covered before
// the window spans MIN_SPAN_M is held, then credited at its net climb from the
// press once the window spans MIN_SPAN_M. Run GAP accumulates everything credited to any lap; distance still
// pending when a lap ends goes to the run at the last known grade. A second
// faster than MAX_SPEED is a GPS jump: that second is left out entirely, from
// GAP and from the altitude-vs-distance points the grade is fitted on.

const GRADE_WINDOW_M = 30.0;
const MIN_SPAN_M = 21.0;
const SETTLE_SEC = 10.0;
const MIN_STEP_M = 1.0;   // don't stack grade samples while standing still
const MAX_GRADE = 40.0;
const MAX_SPEED = 12.5;   // m/s, faster than any runner
const ROLL_SEC = 30.0;
const BUF = 64;           // > KEEP_WINDOW_M / MIN_STEP_M
const ROLL_BUF = 128;     // > ROLL_SEC at 1 Hz
const KEEP_GRADE = 2.0;
const KEEP_WINDOW_M = 60.0;
const KEEP_SPAN_M = 40.0;

// Linear interpolation on a table f from GapCurves.mc (1%-grade grid starting
// at CURVE_G0), linear extrapolation past its ends.
function gapFactor(gradePct, f) {
    var u = gradePct - CURVE_G0;
    var n = f.size();
    if (u <= 0) {
        return f[0] + (f[1] - f[0]) * u;
    }
    if (u >= n - 1) {
        return f[n - 1] + (f[n - 1] - f[n - 2]) * (u - (n - 1));
    }
    var i = u.toNumber();
    return f[i] + (f[i + 1] - f[i]) * (u - i);
}

class GapModel {
    var grade = null;   // percent; null until the first estimate in a lap
    var curve;          // grade-factor table: ROAD_F or TRAIL_F

    private var _hasLast = false;
    private var _lastT = 0;
    private var _lastD = 0.0;
    private var _lastA = 0.0;
    private var _skipD = 0.0;   // distance and climb left out by the jump check
    private var _skipA = 0.0;

    private var _lapT = 0.0;
    private var _lapE = 0.0;
    private var _pendT = 0.0;
    private var _pendD = 0.0;
    private var _sinceLap = 0.0;
    private var _pressD = null;  // where the lap starts, for the net climb of the distance held at its start
    private var _pressA = null;

    private var _runT = 0.0;
    private var _runE = 0.0;
    private var _lastGrade = null;

    private var _bufD;
    private var _bufA;
    private var _bufHead = 0;   // index of the next write
    private var _bufN = 0;

    private var _rollT;
    private var _rollE;
    private var _rollHead = 0;
    private var _rollN = 0;

    function initialize(f) {
        curve = f;
        _bufD = new [BUF];
        _bufA = new [BUF];
        _rollT = new [ROLL_BUF];
        _rollE = new [ROLL_BUF];
        reset();
    }

    function reset() {
        _hasLast = false;
        _lastT = 0;
        _lastD = 0.0;
        _lastA = 0.0;
        _skipD = 0.0;
        _skipA = 0.0;
        _runT = 0.0;
        _runE = 0.0;
        _lastGrade = null;
        _pendT = 0.0;
        _pendD = 0.0;
        _bufHead = 0;
        _bufN = 0;
        lap();
    }

    function lap() {
        if (_pendT > 0) {
            var g = _lastGrade == null ? 0.0 : _lastGrade;
            _runT += _pendT;
            _runE += _pendD * gapFactor(g, curve);
        }
        _lapT = 0.0;
        _lapE = 0.0;
        _pendT = 0.0;
        _pendD = 0.0;
        _rollHead = 0;
        _rollN = 0;
        _pressD = _hasLast ? _lastD - _skipD : null;
        _pressA = _hasLast ? _lastA - _skipA : null;
        var g = null;
        if (_bufN > 0) {
            g = slope(_bufD[(_bufHead - 1 + BUF) % BUF], KEEP_WINDOW_M, KEEP_SPAN_M);
        }
        if (g != null && g <= KEEP_GRADE && g >= -KEEP_GRADE) {
            _sinceLap = SETTLE_SEC;  // nothing to settle: points go on from the press
            return;
        }
        _sinceLap = 0.0;
        grade = null;
        _bufHead = 0;
        _bufN = 0;
    }

    // timerMs: Activity.Info.timerTime; dist: elapsedDistance (m); alt: altitude (m).
    function update(timerMs, dist, alt) {
        if (timerMs == null || dist == null || alt == null) {
            return;
        }
        if (!_hasLast) {
            _hasLast = true;
            _lastT = timerMs;
            _lastD = dist;
            _lastA = alt;
            _pressD = dist;
            _pressA = alt;
            return;
        }
        var dt = (timerMs - _lastT) / 1000.0;
        var dd = dist - _lastD;
        if (dd < 0) {
            dd = 0.0;
        }
        var da = alt - _lastA;
        _lastT = timerMs;
        _lastD = dist;
        _lastA = alt;
        if (dt <= 0) {
            return;  // timer stopped
        }
        _sinceLap += dt;
        if (dd > MAX_SPEED * dt) {
            _skipD += dd;
            _skipA += da;
            return;
        }
        dist -= _skipD;
        alt -= _skipA;

        if (_sinceLap >= SETTLE_SEC) {
            if (_bufN == 0 || dist - _bufD[(_bufHead - 1 + BUF) % BUF] >= MIN_STEP_M) {
                push(dist, alt);
            }
        }

        var g = fitGrade(dist);
        if (g == null) {
            _pendT += dt;
            _pendD += dd;
            return;
        }
        grade = g;
        _lastGrade = g;
        var t = _pendT + dt;
        var e = dd * gapFactor(g, curve);
        if (_pendD > 0) {
            e += _pendD * gapFactor(heldGrade(dist, alt, g), curve);
        }
        _pendT = 0.0;
        _pendD = 0.0;
        _lapT += t;
        _lapE += e;
        _runT += t;
        _runE += e;
        _rollT[_rollHead] = t;
        _rollE[_rollHead] = e;
        _rollHead = (_rollHead + 1) % ROLL_BUF;
        if (_rollN < ROLL_BUF) {
            _rollN += 1;
        }
    }

    // Grade to credit the distance held at the lap's start at: its net climb
    // from the press, which spans the whole held stretch (the first estimate
    // covers only its far end); g if the press is unknown or too near.
    private function heldGrade(dist, alt, g) {
        if (_pressD == null || dist - _pressD < MIN_SPAN_M) {
            return g;
        }
        var net = 100.0 * (alt - _pressA) / (dist - _pressD);
        if (net > MAX_GRADE) {
            return MAX_GRADE;
        }
        if (net < -MAX_GRADE) {
            return -MAX_GRADE;
        }
        return net;
    }

    private function push(d, a) {
        _bufD[_bufHead] = d;
        _bufA[_bufHead] = a;
        _bufHead = (_bufHead + 1) % BUF;
        if (_bufN < BUF) {
            _bufN += 1;
        }
    }

    private function fitGrade(dnow) {
        return slope(dnow, GRADE_WINDOW_M, MIN_SPAN_M);
    }

    // Grade (%) fitted to the points within windowM before dnow, or null if they span less than minSpanM.
    private function slope(dnow, windowM, minSpanM) {
        var lo = dnow - windowM;
        var n = 0;
        var sd = 0.0;
        var sa = 0.0;
        var dmin = dnow;
        for (var k = 0; k < _bufN; k++) {
            var i = (_bufHead - 1 - k + BUF) % BUF;
            var d = _bufD[i];
            if (d < lo) {
                break;
            }
            n += 1;
            sd += d;
            sa += _bufA[i];
            dmin = d;
        }
        if (n < 3 || dnow - dmin < minSpanM) {
            return null;
        }
        var md = sd / n;
        var ma = sa / n;
        var sdd = 0.0;
        var sda = 0.0;
        for (var k = 0; k < n; k++) {
            var i = (_bufHead - 1 - k + BUF) % BUF;
            var x = _bufD[i] - md;
            sdd += x * x;
            sda += x * (_bufA[i] - ma);
        }
        var g = 100.0 * sda / sdd;
        if (g > MAX_GRADE) {
            g = MAX_GRADE;
        } else if (g < -MAX_GRADE) {
            g = -MAX_GRADE;
        }
        return g;
    }

    // Lap GAP as a flat-equivalent speed (m/s), or null before the first grade estimate.
    function lapSpeed() {
        return _lapT > 0 ? _lapE / _lapT : null;
    }

    function runSpeed() {
        return _runT > 0 ? _runE / _runT : null;
    }

    function rollSpeed() {
        var t = 0.0;
        var e = 0.0;
        for (var k = 0; k < _rollN; k++) {
            var i = (_rollHead - 1 - k + ROLL_BUF) % ROLL_BUF;
            t += _rollT[i];
            e += _rollE[i];
            if (t >= ROLL_SEC) {
                break;
            }
        }
        return t > 0 ? e / t : null;
    }
}
