# GAP data fields (Enduro 3)

Four Connect IQ data fields, each one value drawn like a native field so they
mix with any layout: **Lap GAP**, **Run GAP**, **30s GAP** (rolling, resets on
lap) and **Grade**. Built for pacing repeats on steady climbs: press lap at the
bottom and at the top.

All four run the same model (`source/GapModel.mc`); `variants/<name>/` holds
each one's mode, name and manifest (own app ID).

A fifth field, **Lap Vert Speed** (`variants/vam/`, its own code, no GAP
model), shows lap-average vertical speed: altitude change since the lap began
over timer time since then, in m/h or ft/h following the watch's elevation
units, negative going down. It reads `--` for the first 20 s of each lap and
records nothing to the FIT file (lap ascent, descent and time are already in
the lap messages). It works in any activity profile.

- In a workout, each step that ends (by the lap key or its own duration)
  starts a new lap, as it does in the watch's own lap messages.
- A lap pressed on gentle ground (the last 60 m within ±2%, as for strides on
  the flat) keeps the grade points from before the press, so it has a GAP from
  its first second. On steeper ground, such as the turnaround of a hill repeat,
  the lap starts afresh and reads `--` for roughly its first 20 s: altitude from
  the first 10 s is ignored (barometric lag would carry the turnaround into the
  grade), and the first estimate needs a 21 m span. That distance is credited
  once the estimate exists, at its own net climb from the press (the first
  estimate sees only its far end), so the lap total still covers the whole lap.
  Over 261 recorded runs this halved the error of laps under 90 s (±4.0% to
  ±2.3% RMS against an offline grade fitted within each lap).
- A second faster than 12.5 m/s is taken as a GPS jump and left out: its
  time and distance don't count toward GAP, and its distance and climb are
  dropped from the points the grade is fitted on.
- Grade adjustment uses a road curve and a trail curve built into the fields
  (`source/GapCurves.mc`; see Grade curves below). In a Trail Run activity
  profile the fields use the trail curve, in any other profile the road curve.
  Until you load your own, both are Garmin's curve, fit to the GAP speed the
  Enduro 3 records each second (see `reference/gap_model.py`); within ±12% it
  agrees with Strava's to about 3%.
- Lap GAP records all four values in the FIT file: `gap_lap` (lap, m/s),
  `gap_run` (session, m/s), `gap_roll` (record, m/s), `gap_grade` (record, %).
  The other three only display. When each app wrote its own FIT field, the
  30s GAP and Grade fields crashed at startup on the Enduro 3.
- Older Garmins allow only two Connect IQ fields per activity; whether the
  Enduro 3 allows more is set by its firmware.

## Grade curves

`update_curves.py` puts curves into the fields. By default it takes the
current road and trail curves of the app's profile `me`; give `--road` or
`--trail` alone to change one surface and keep the other:

    PY=~/code/mikes-app/.venv/bin/python
    $PY update_curves.py                       # both, from the app (--profile NAME for another)
    $PY update_curves.py --road my_road.dat    # road only
    $PY update_curves.py --trail garmin        # trail back to Garmin's curve

Each takes `app`, a table file (first two columns grade % and factor, `#`
comments, as `mikes_app` and vertmaxxer read), or a built-in: `garmin`,
`strava`, `minetti`. It prints what each table now is, then rebuild and copy
the fields to the watch (Build and install, steps 3 and 5).

A curve is evaluated as `mikes_app`'s `GradeCurve` does, so the fields, the
planner and the route finder agree: linear within a fitted table, and past its
own grades along Strava's curve scaled to meet the table at each end. It is
tabulated from −40% to +40% (the model's grade clamp) in 1% steps, 81 values
per surface, about 1 KB of the field's 128 KB memory. Past ±40% the field
continues the end segment linearly. At the grid points the tables equal
`GradeCurve` to the 5 written decimals. Between grid points, past a fitted
table's own grades, they smooth over the wiggles in Strava's table by up to
0.4% (0.2% averaged over 1% of grade).

The fields read the activity profile once, at their first update. A profile
whose sub-sport is trail (Trail Run) gets the trail table. Every other profile
gets the road table, and so does a device that can't report the profile.

`reference/test_curves.py` checks without the SDK that `source/GapCurves.mc`
and `reference/gap_curves.py` (the Python twin's copy) hold the same numbers,
and that they equal `GradeCurve` for a fitted table and for `garmin`:

    ~/code/mikes-app/.venv/bin/python reference/test_curves.py

## Algorithm and tuning

`reference/gap_model.py` mirrors `source/GapModel.mc` line for line. Tune and
test there, then copy any constant changes into the `.mc`. Its default curve
is Garmin's; pass `curve=gap_curves.ROAD, curve_g0=gap_curves.G0` (or TRAIL)
to use the tables built into the fields.

    cd reference && python validate.py ../../runs_block2/19081683642_ACTIVITY.fit

The synthetic check shows lap-GAP error from grade estimation alone of about
±0.4–0.7% (1 sd) on a steady 5–12% grade, with up to 3 s of barometer lag. GPS
distance error is separate and usually larger.

Grade is fitted over the trailing 30 m. Mike's App fits the grade curve
against a slope centred on each point (±20 m); a trailing window lags that by
half its width. Over 24 recorded road runs, 30 s GAP from a trailing 30 m
window differs from the centred definition by 4.3% RMS (median run), against
6.9% for 50 m, while whole-run GAP agrees to about 0.1% either way. The
price on steady climbs is lap-GAP scatter of ±0.5% instead of ±0.36% at 8%.

`reference/climb_vs_dem.py` checks this on real runs against 3DEP elevation
sampled along the GPS track (needs vertmaxxer). On four Enduro 3 runs up a
road climb in Cold Spring, barometric altitude lags the DEM by 0.6–2 s, well
within what the 10 s settle covers. On the steady ~11.5% upper section, lap
GAP matched the DEM-based value within −0.1% ± 1.1% over 5 passes. On the full
climb, which mixes flat stretches with 10–16% pitches, lap GAP came out 5.7%
below the DEM value. Grade computed directly from the barometric altitude
shows nearly the same gap, so the cause is how much short-scale grade detail
each source resolves, not the field's algorithm.

`reference/fit_garmin_curve.py runs/*.fit --plot out.png` regenerates the
Garmin table from recorded runs and plots it against Strava and Minetti.

`reference/test_gap_model.py` checks the Python twin on synthetic climbs
(plain Python, or pytest).

`test/GapModelTest.mc` (generated by `reference/make_mc_test.py`) replays a
recorded climb, with one lap pressed on the flat before it and three on steep
ground, through `GapModel.mc` in the simulator, once with a road and
once with a trail curve, and once more on the road curve with a 40 m distance
jump spliced in, and checks each against the Python twin to 0.1%. The
test carries its own copy of the two curves (Strava's and Minetti's unless
`--road`/`--trail` say otherwise), so it doesn't change when you update the
fields' curves. Regenerate it after changing either model, then run it with
the simulator open (`connectiq`):

    cd reference && python make_mc_test.py ../../runs/25267502527_ACTIVITY.fit 1780 1860,2046,2190,2202 2337 && cd ..
    monkeyc --unit-test -d enduro3 -f test.jungle -o bin/GapFieldTest.prg -y developer_key.der
    monkeydo bin/GapFieldTest.prg enduro3 -t

## Build and install

1. Install the Connect IQ SDK Manager (developer.garmin.com/connect-iq/sdk),
   then download the current SDK and the Enduro 3 device.
2. Generate a developer key once:
   `openssl genrsa -out developer_key.pem 4096 && openssl pkcs8 -topk8 -inform PEM -outform DER -in developer_key.pem -out developer_key.der -nocrypt`
3. Build all five: `./build.sh` (writes `bin/Gap_{lap,run,roll,grade,vam}.prg`).
   After `update_curves.py`, rebuild and copy `Gap_lap`, `Gap_run` and
   `Gap_roll` again; Grade doesn't use the curves.
4. Simulator: run `connectiq`, then `monkeydo bin/Gap_lap.prg enduro3`. FIT
   playback, timer and Lap controls are under Simulation → Activity Data. The
   simulator recomputes distance from GPS positions without the cos(latitude)
   factor, so its paces and grades are off; use it for display and lap behavior.
5. Sideload: copy the `.prg` files to `GARMIN/APPS/` on the watch. On macOS
   that needs an MTP client such as OpenMTP. Then add fields to data screens
   under the activity's settings, in the Connect IQ section.

The settings screen in Garmin Connect only works for apps installed from the
store, so the constants live in code.
