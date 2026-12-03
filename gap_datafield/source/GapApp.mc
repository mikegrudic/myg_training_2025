import Toybox.Application;

class GapApp extends Application.AppBase {
    function initialize() {
        AppBase.initialize();
    }

    function getInitialView() {
        return [new GapField()];
    }
}
