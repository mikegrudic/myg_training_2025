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
        // Before the timer starts (t == 0) the start point follows the watch,
        // so the first lap begins at the altitude where the timer started.
        if (_t0 == null || t == 0) {
            _t0 = t;
            _a0 = a;
        }
        var dt = t - _t0;
        if (dt < MIN_LAP_MS) {
            return "--";
        }
        var v = (a - _a0) / _unitM * 3600000.0 / dt;
        return v.format("%.0f");
    }

    function onTimerLap() {
        // Start the new lap now rather than at the next compute, up to 1 s later.
        var info = Activity.getActivityInfo();
        if (info != null && info.timerTime != null && info.altitude != null) {
            _t0 = info.timerTime;
            _a0 = info.altitude;
        } else {
            _t0 = null;
        }
    }

    function onTimerReset() {
        _t0 = null;
    }
}
