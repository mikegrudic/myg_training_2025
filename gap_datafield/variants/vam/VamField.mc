import Toybox.Activity;
import Toybox.Application;
import Toybox.System;
import Toybox.WatchUi;

class VamApp extends Application.AppBase {
    function initialize() {
        AppBase.initialize();
    }

    function getInitialView() {
        return [new VamField()];
    }
}

// Lap-average vertical speed: altitude change since the lap began over timer
// time since then, in m/h or ft/h per the watch's elevation units. Negative
// going down. Does not use the GAP model and writes nothing to the FIT file.
class VamField extends WatchUi.SimpleDataField {
    // Below this much lap time a value would be mostly barometer noise.
    const MIN_LAP_MS = 20000;

    private var _unitM;
    private var _t0;
    private var _a0;
    private var _preA;   // last altitude before the timer started, for the log
    private var _n = 0;  // updates since the lap began, for the log
    const LOG_N = 120;

    function initialize() {
        SimpleDataField.initialize();
        var feet = System.getDeviceSettings().elevationUnits == System.UNIT_STATUTE;
        _unitM = feet ? 0.3048 : 1.0;
        label = feet ? "Lap Vert ft/h" : "Lap Vert m/h";
    }

    function compute(info) {
        var t = info.timerTime;
        var a = info.altitude;
        if (t == null || a == null) {
            return "--";
        }
        // The first lap starts at the first reading with the timer running, not
        // the last one before: pre-start altitude can differ from the activity's.
        if (t == 0) {
            _t0 = null;
            _preA = a;
            return "--";
        }
        if (_t0 == null) {
            _t0 = t;
            _a0 = a;
            _n = 0;
            System.println("start timer=" + t + " alt=" + a + " prestart_alt=" + _preA);
        }
        var dt = t - _t0;
        var s = "--";
        if (dt >= MIN_LAP_MS) {
            s = ((a - _a0) / _unitM * 3600000.0 / dt).format("%.0f");
        }
        // Log the start of each lap, where the value is most fragile.
        _n += 1;
        if (_n <= LOG_N && _n % 5 == 0) {
            System.println("t=" + t + " lap_dt=" + dt + " alt=" + a + " lap_alt0=" + _a0 + " shown=" + s);
        }
        return s;
    }

    function onTimerLap() {
        // Start the new lap now rather than at the next compute, up to 1 s later.
        var info = Activity.getActivityInfo();
        if (info != null && info.timerTime != null && info.altitude != null) {
            _t0 = info.timerTime;
            _a0 = info.altitude;
            _n = 0;
            System.println("lap timer=" + _t0 + " alt=" + _a0);
        } else {
            _t0 = null;
        }
    }

    function onTimerReset() {
        _t0 = null;
    }
}
