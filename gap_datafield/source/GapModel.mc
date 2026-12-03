// Mirror of reference/gap_model.py, which is where this algorithm is tested
// and tuned. Change both together.
//
// Grade-adjusted distance is accumulated as sum(f(grade) * dd); GAP speed is
// that divided by timer time. Grade is a least-squares slope of altitude vs
// distance over a trailing distance window that never reaches back past the
// last lap press. Altitude from the first SETTLE_SEC of a lap is ignored,
// since barometric lag carries the turnaround into it; distance covered
// before the window spans MIN_SPAN_M is held and credited at the first grade
// estimate. Run GAP accumulates everything credited to any lap; distance still
// pending when a lap ends goes to the run at the last known grade.

const GRADE_WINDOW_M = 50.0;
const MIN_SPAN_M = 35.0;
const SETTLE_SEC = 10.0;
const MIN_STEP_M = 1.0;   // don't stack grade samples while standing still
const MAX_GRADE = 40.0;
const ROLL_SEC = 30.0;
const BUF = 64;           // > GRADE_WINDOW_M / MIN_STEP_M
const ROLL_BUF = 128;     // > ROLL_SEC at 1 Hz

// Garmin's GAP factor on a 1%-grade grid starting at GAP_G0; see
// reference/gap_model.py for where it comes from.
const GAP_G0 = -24.0;
const GAP_F = [
    1.0370, 1.0157, 0.9955, 0.9767, 0.9594, 0.9439, 0.9303, 0.9186, 0.9089, 0.9012,
    0.8954, 0.8916, 0.8896, 0.8895, 0.8910, 0.8943, 0.8991, 0.9056, 0.9136, 0.9232,
    0.9345, 0.9475, 0.9625, 0.9795, 0.9989, 1.0210, 1.0462, 1.0750, 1.1080, 1.1458,
    1.1892, 1.2391, 1.2965, 1.3623, 1.4380, 1.5247, 1.6241, 1.7377, 1.8673
];

// Linear interpolation on the grid, linear extrapolation past its ends.
function gapFactor(gradePct) {
    var u = gradePct - GAP_G0;
    var n = GAP_F.size();
    if (u <= 0) {
        return GAP_F[0] + (GAP_F[1] - GAP_F[0]) * u;
    }
    if (u >= n - 1) {
        return GAP_F[n - 1] + (GAP_F[n - 1] - GAP_F[n - 2]) * (u - (n - 1));
    }
    var i = u.toNumber();
    return GAP_F[i] + (GAP_F[i + 1] - GAP_F[i]) * (u - i);
}

class GapModel {
    var grade = null;   // percent; null until the first estimate in a lap

    private var _hasLast = false;
    private var _lastT = 0;
    private var _lastD = 0.0;

    private var _lapT = 0.0;
    private var _lapE = 0.0;
    private var _pendT = 0.0;
    private var _pendD = 0.0;
    private var _sinceLap = 0.0;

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

    function initialize() {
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
        _runT = 0.0;
        _runE = 0.0;
        _lastGrade = null;
        _pendT = 0.0;
        _pendD = 0.0;
        lap();
    }

    function lap() {
        if (_pendT > 0) {
            var g = _lastGrade == null ? 0.0 : _lastGrade;
            _runT += _pendT;
            _runE += _pendD * gapFactor(g);
        }
        _lapT = 0.0;
        _lapE = 0.0;
        _pendT = 0.0;
        _pendD = 0.0;
        _sinceLap = 0.0;
        grade = null;
        _bufHead = 0;
        _bufN = 0;
        _rollHead = 0;
        _rollN = 0;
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
            return;
        }
        var dt = (timerMs - _lastT) / 1000.0;
        var dd = dist - _lastD;
        if (dd < 0) {
            dd = 0.0;
        }
        _lastT = timerMs;
        _lastD = dist;
        if (dt <= 0) {
            return;  // timer stopped
        }
        _sinceLap += dt;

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
        var e = (_pendD + dd) * gapFactor(g);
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

    private function push(d, a) {
        _bufD[_bufHead] = d;
        _bufA[_bufHead] = a;
        _bufHead = (_bufHead + 1) % BUF;
        if (_bufN < BUF) {
            _bufN += 1;
        }
    }

    private function fitGrade(dnow) {
        var lo = dnow - GRADE_WINDOW_M;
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
        if (n < 3 || dnow - dmin < MIN_SPAN_M) {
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
