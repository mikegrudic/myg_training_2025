import Toybox.Activity;
import Toybox.FitContributor;
import Toybox.System;
import Toybox.WatchUi;

enum {
    MODE_LAP,
    MODE_RUN,
    MODE_ROLL,
    MODE_GRADE
}

// One value per app, picked by MODE in variants/<name>/Mode.mc, drawn by the
// watch like a native field. Only the Lap GAP app writes to the FIT file, and it
// records all four values: data fields that each write FIT fields can crash at
// startup when several run in one activity (seen on the Enduro 3).
class GapField extends WatchUi.SimpleDataField {
    private var _model;
    private var _paceUnitM;
    private var _fitLap;
    private var _fitRun;
    private var _fitRoll;
    private var _fitGrade;
    private var _curveSet = false;

    function initialize() {
        SimpleDataField.initialize();
        label = LABEL;
        _model = new GapModel(ROAD_F);
        _paceUnitM = System.getDeviceSettings().paceUnits == System.UNIT_STATUTE ? 1609.344 : 1000.0;
        log("init");
        if (MODE == MODE_LAP) {
            // Updated every second, so the lap field holds the finished lap's
            // value whenever the lap message gets written.
            _fitLap = createField("gap_lap", 0, FitContributor.DATA_TYPE_FLOAT,
                {:mesgType => FitContributor.MESG_TYPE_LAP, :units => "m/s"});
            _fitRun = createField("gap_run", 1, FitContributor.DATA_TYPE_FLOAT,
                {:mesgType => FitContributor.MESG_TYPE_SESSION, :units => "m/s"});
            _fitRoll = createField("gap_roll", 2, FitContributor.DATA_TYPE_FLOAT,
                {:mesgType => FitContributor.MESG_TYPE_RECORD, :units => "m/s"});
            _fitGrade = createField("gap_grade", 3, FitContributor.DATA_TYPE_FLOAT,
                {:mesgType => FitContributor.MESG_TYPE_RECORD, :units => "%"});
        }
    }

    function compute(info) {
        if (!_curveSet) {
            // Picked on the first update, from inside the running activity.
            _curveSet = true;
            if (isTrail()) {
                _model.curve = TRAIL_F;
            }
            log(isTrail() ? "curve trail" : "curve road");
        }
        _model.update(info.timerTime, info.elapsedDistance, info.altitude);
        if (_fitLap != null) {
            record(_fitLap, _model.lapSpeed());
            record(_fitRun, _model.runSpeed());
            record(_fitRoll, _model.rollSpeed());
            record(_fitGrade, _model.grade);
        }
        if (MODE == MODE_GRADE) {
            var g = _model.grade;
            return g == null ? "--" : g.format("%.1f");
        }
        var v = MODE == MODE_LAP ? _model.lapSpeed() : MODE == MODE_RUN ? _model.runSpeed() : _model.rollSpeed();
        return fmtPace(v);
    }

    // A trail-run activity profile; false if the profile can't be read.
    private function isTrail() {
        if (!(Activity has :getProfileInfo)) {
            return false;
        }
        var p = Activity.getProfileInfo();
        return p != null && p.subSport == Activity.SUB_SPORT_TRAIL;
    }

    private function record(field, v) {
        if (v != null) {
            field.setData(v);
        }
    }

    function onTimerLap() {
        log("lap");
        _model.lap();
    }

    // In a workout, a step that ends (by the lap key or its own duration) starts
    // a new lap without calling onTimerLap. lap() twice in a row is harmless.
    function onWorkoutStepComplete() {
        log("step");
        _model.lap();
    }

    function onTimerReset() {
        log("reset");
        _model.reset();
    }

    function onTimerStart() {
        log("start");
    }

    function onTimerStop() {
        log("stop");
    }

    function onTimerPause() {
        log("pause");
    }

    function onTimerResume() {
        log("resume");
    }

    // System.println lands in GARMIN/APPS/LOGS/<PRG name>.TXT, if that file exists on the watch.
    private function log(event) {
        var c = System.getClockTime();
        var info = Activity.getActivityInfo();
        var t = info == null ? null : info.timerTime;
        var d = info == null ? null : info.elapsedDistance;
        System.println(c.hour.format("%02d") + ":" + c.min.format("%02d") + ":" + c.sec.format("%02d")
            + " " + event + " timer=" + t + " dist=" + d
            + " lap=" + _model.lapSpeed() + " run=" + _model.runSpeed());
    }

    private function fmtPace(speed) {
        if (speed == null || speed < 0.3) {
            return "--";
        }
        var total = (_paceUnitM / speed + 0.5).toNumber();
        if (total >= 3600) {
            return "--";
        }
        return (total / 60).format("%d") + ":" + (total % 60).format("%02d");
    }
}
