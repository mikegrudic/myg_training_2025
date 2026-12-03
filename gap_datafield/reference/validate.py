"""Check GapModel on (1) synthetic steady-grade hill repeats with sensor noise
and (2) a replayed FIT file against an offline, centered-window estimate.

    python validate.py [activity.fit]
"""

import sys

import numpy as np

from gap_model import GapModel, factor


def synthetic_session(rng, grade, climb_m=400.0, reps=6, v_up=3.0, v_down=2.5,
                      gps_noise=0.03, baro_sigma=0.15, baro_tau=3.0, quant=0.2):
    """1 Hz samples of a lap-at-bottom / lap-at-top repeat session.

    Returns (timer_ms, measured_dist, measured_alt, lap_starts, climb_flags).
    Measured distance has per-second multiplicative noise; measured altitude is
    the true altitude through a first-order lag, plus white noise, quantized.
    """
    t_ms, d_true, d_meas, a_true, laps, climbs = [], [], [], [], [], []
    t, x, xm, i = 0, 0.0, 0.0, 0
    for _ in range(reps):
        for up in (True, False):
            laps.append(i)
            climbs.append(up)
            v = v_up if up else v_down
            pos = 0.0
            while pos < climb_m:
                step = v * (1 + 0.05 * rng.standard_normal())
                pos += step
                x += step
                xm += step * (1 + gps_noise * rng.standard_normal())
                t += 1000
                h = (pos if up else climb_m - pos) * grade / 100
                t_ms.append(t); d_true.append(x); d_meas.append(xm); a_true.append(h)
                i += 1
    a_true = np.array(a_true)
    a_lag = np.empty_like(a_true)
    a_lag[0] = a_true[0]
    k = 1 - np.exp(-1 / baro_tau) if baro_tau > 0 else 1.0
    for j in range(1, len(a_true)):
        a_lag[j] = a_lag[j - 1] + k * (a_true[j] - a_lag[j - 1])
    a_meas = a_lag + baro_sigma * rng.standard_normal(len(a_lag))
    a_meas = np.round(a_meas / quant) * quant
    return np.array(t_ms), np.array(d_meas), a_meas, laps, climbs


def replay(t_ms, dist, alt, lap_starts, **kw):
    """Run GapModel over a session; return per-lap (time, equivalent dist, dist)."""
    m = GapModel(**kw)
    out = []
    starts = set(lap_starts[1:])
    lap_d0 = dist[0]
    for i in range(len(t_ms)):
        if i in starts:
            out.append((m.lap_t, m.lap_e, dist[i - 1] - lap_d0, m.pend_d))
            lap_d0 = dist[i - 1]
            m.lap()
        m.update(int(t_ms[i]), float(dist[i]), float(alt[i]))
    out.append((m.lap_t, m.lap_e, dist[-1] - lap_d0, m.pend_d))
    return out


def synthetic_report():
    print("Synthetic repeats: 400 m climbs, lap at top and bottom.")
    print("error = lap GAP / (f(true grade) * measured lap pace) - 1; isolates the grade estimate\n")
    configs = [
        ("default", {}),
        ("no settle", dict(settle_sec=0.0)),
        ("settle 20 s", dict(settle_sec=20.0)),
        ("20 m span, no settle", dict(min_span_m=20.0, settle_sec=0.0)),
    ]
    for grade in (5.0, 8.0, 12.0):
        for tau in (0.0, 3.0, 5.0, 8.0):
            for name, kw in configs:
                errs = []
                for seed in range(40):
                    rng = np.random.default_rng(seed)
                    t, d, a, laps, climbs = synthetic_session(rng, grade, baro_tau=tau)
                    for (lt, le, ld, _), up in zip(replay(t, d, a, laps, **kw), climbs):
                        if up and lt > 0:
                            # distance credited = ld (pending is flushed by lap end)
                            errs.append(le / (ld * factor(grade)) - 1)
                errs = np.array(errs) * 100
                print(f"grade {grade:4.1f}%  baro lag {tau:.0f}s  {name:26s} "
                      f"mean {errs.mean():+5.2f}%  sd {errs.std():4.2f}%  worst {np.abs(errs).max():4.2f}%")
        print()


def rolling_report():
    rng = np.random.default_rng(0)
    grade = 8.0
    t, d, a, laps, climbs = synthetic_session(rng, grade, reps=20, baro_tau=3.0)
    m = GapModel()
    starts = set(laps[1:])
    up_iter = iter(climbs)
    up = next(up_iter)
    ratios = []
    since_lap = 0
    prev_d = d[0]
    for i in range(len(t)):
        if i in starts:
            m.lap()
            up = next(up_iter)
            since_lap = 0
        m.update(int(t[i]), float(d[i]), float(a[i]))
        since_lap += 1
        if up and since_lap > 40:
            # reference: same 30 s of measured distance at the true grade
            j0 = max(i - 30, 0)
            ref = (d[i] - d[j0]) * factor(grade) / ((t[i] - t[j0]) / 1000)
            ratios.append(m.roll_speed() / ref - 1)
        prev_d = d[i]
    r = np.array(ratios) * 100
    print(f"Rolling 30 s GAP mid-climb, 8%, 3 s baro lag: mean {r.mean():+.2f}%  sd {r.std():.2f}%\n")


def fit_report(path):
    import fitparse

    ff = fitparse.FitFile(path)
    recs = [r.get_values() for r in ff.get_messages("record")]
    recs = [r for r in recs if r.get("distance") is not None and r.get("enhanced_altitude") is not None]
    ts = np.array([r["timestamp"].timestamp() for r in recs])
    dist = np.array([r["distance"] for r in recs], float)
    alt = np.array([r["enhanced_altitude"] for r in recs], float)
    lap_t0 = [l.get_values()["start_time"].timestamp() for l in fitparse.FitFile(path).get_messages("lap")]
    lap_starts = [int(np.searchsorted(ts, x)) for x in lap_t0]
    t_ms = ((ts - ts[0]) * 1000).astype(int)

    online = replay(t_ms, dist, alt, lap_starts)

    # Offline: centered least-squares slope over +-25 m on the whole record.
    g = np.empty_like(dist)
    for i in range(len(dist)):
        w = np.abs(dist - dist[i]) <= 25.0
        x = dist[w] - dist[w].mean()
        g[i] = 100 * np.dot(x, alt[w] - alt[w].mean()) / max(np.dot(x, x), 1e-9)
    f_off = np.array([factor(x) for x in np.clip(g, -40, 40)])
    dd = np.diff(dist, prepend=dist[0])

    print(f"Replay of {path}: online vs offline (centered) effective GAP factor per lap")
    bounds = lap_starts[1:] + [len(dist)]
    for k, (s, e) in enumerate(zip(lap_starts, bounds)):
        off = np.sum(f_off[s:e] * dd[s:e]) / max(dist[e - 1] - dist[s], 1)
        lt, le, ld, pend = online[k]
        on = le / ld if ld > 0 else float("nan")
        rise = alt[e - 1] - alt[s]
        print(f"  lap {k + 1}: {ld:6.0f} m  net {rise:+5.1f} m  online {on:.4f}  offline {off:.4f}  "
              f"diff {100 * (on / off - 1):+5.2f}%")


if __name__ == "__main__":
    synthetic_report()
    rolling_report()
    if len(sys.argv) > 1:
        fit_report(sys.argv[1])
