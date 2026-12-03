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
// watch like a native field. Each app also writes its value to the FIT file
// as a developer field (speeds in m/s).
class GapField extends WatchUi.SimpleDataField {
    private var _model;
    private var _paceUnitM;
    private var _fitField;

    function initialize() {
        SimpleDataField.initialize();
        label = LABEL;
        _model = new GapModel();
        _paceUnitM = System.getDeviceSettings().paceUnits == System.UNIT_STATUTE ? 1609.344 : 1000.0;
        if (MODE == MODE_LAP) {
            // Updated every second, so it holds the finished lap's value
            // whenever the lap message gets written.
            _fitField = createField("gap_lap", 0, FitContributor.DATA_TYPE_FLOAT,
                {:mesgType => FitContributor.MESG_TYPE_LAP, :units => "m/s"});
        } else if (MODE == MODE_RUN) {
            _fitField = createField("gap_run", 0, FitContributor.DATA_TYPE_FLOAT,
                {:mesgType => FitContributor.MESG_TYPE_SESSION, :units => "m/s"});
        } else if (MODE == MODE_ROLL) {
            _fitField = createField("gap_roll", 0, FitContributor.DATA_TYPE_FLOAT,
                {:mesgType => FitContributor.MESG_TYPE_RECORD, :units => "m/s"});
        } else {
            _fitField = createField("gap_grade", 0, FitContributor.DATA_TYPE_FLOAT,
                {:mesgType => FitContributor.MESG_TYPE_RECORD, :units => "%"});
        }
    }

    function compute(info) {
        _model.update(info.timerTime, info.elapsedDistance, info.altitude);
        var v;
        if (MODE == MODE_LAP) {
            v = _model.lapSpeed();
        } else if (MODE == MODE_RUN) {
            v = _model.runSpeed();
        } else if (MODE == MODE_ROLL) {
            v = _model.rollSpeed();
        } else {
            v = _model.grade;
        }
        if (v != null) {
            _fitField.setData(v);
        }
        if (MODE == MODE_GRADE) {
            return v == null ? "--" : v.format("%.1f");
        }
        return fmtPace(v);
    }

    function onTimerLap() {
        _model.lap();
    }

    function onTimerReset() {
        _model.reset();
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
