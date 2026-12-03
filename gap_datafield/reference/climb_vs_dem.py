"""Compare GapModel lap GAP on a repeated climb with a reference from 3DEP
elevation sampled along the GPS track, and estimate barometric altitude lag
behind the DEM for each run.

Takes the climb (by index, or the biggest) from a reference run, finds every
pass over it in the other runs, and treats each pass as a lap pressed at the
bottom and the top. Needs vertmaxxer for the DEM.

    python climb_vs_dem.py [CLIMB_INDEX] REF.fit RUN.fit [RUN.fit ...]
"""

import sys

import fitparse
import numpy as np

from gap_model import GapModel, factor  # noqa: E402
from vertmaxxer.core import DEM  # noqa: E402

SC = 180 / 2**31
R = 6371000.0


def load(path):
    recs = [r.get_values() for r in fitparse.FitFile(path).get_messages("record")]
    keep = [r for r in recs if r.get("position_lat") is not None and r.get("distance") is not None
            and r.get("enhanced_altitude") is not None]
    if len(keep) < 100:
        return None
    return dict(
        t=np.array([r["timestamp"].timestamp() for r in keep]),
        lat=np.array([r["position_lat"] * SC for r in keep]),
        lon=np.array([r["position_long"] * SC for r in keep]),
        d=np.array([r["distance"] for r in keep], float),
        alt=np.array([r["enhanced_altitude"] for r in keep], float),
    )


def dist_m(lat1, lon1, lat2, lon2):
    x = np.radians(lon2 - lon1) * np.cos(np.radians((lat1 + lat2) / 2))
    y = np.radians(lat2 - lat1)
    return R * np.hypot(x, y)


def climbs(d, alt, tol=4.0):
    """(i, j) of ascents, ending when altitude drops tol below the running max."""
    out, i, jmax = [], 0, 0
    for k in range(1, len(alt)):
        if alt[k] > alt[jmax]:
            jmax = k
        if alt[k] < alt[jmax] - tol or k == len(alt) - 1:
            if alt[jmax] - alt[i] > 20:
                out.append((i, jmax))
            i = jmax = k
        if alt[k] < alt[i]:
            i = k
            jmax = max(jmax, k)
    return out


def dem_profile(dem, lat, lon, d, smooth_m=20.0):
    z = dem(lat, lon)
    # centered running mean over distance
    out = np.empty_like(z)
    for k in range(len(d)):
        w = np.abs(d - d[k]) <= smooth_m / 2
        out[k] = z[w].mean()
    return out


def eff_factor(d, z, i, j, half=15.0):
    """Distance-weighted GAP factor over [i, j] from a centered-window slope of z(d)."""
    tot = 0.0
    for k in range(i + 1, j + 1):
        w = np.abs(d - d[k]) <= half
        x = d[w] - d[w].mean()
        g = 100 * np.dot(x, z[w] - z[w].mean()) / max(np.dot(x, x), 1e-9)
        tot += factor(np.clip(g, -40, 40)) * (d[k] - d[k - 1])
    return tot / (d[j] - d[i])


def online_factor(r, i, j):
    m = GapModel()
    t_ms = ((r["t"] - r["t"][0]) * 1000).astype(int)
    for k in range(0, j + 1):
        if k == i + 1:
            m.lap()  # lap pressed at the bottom: first delta counted is i -> i+1
        m.update(int(t_ms[k]), float(r["d"][k]), float(r["alt"][k]))
    credited = r["d"][j] - r["d"][i] - m.pend_d
    return m.lap_e / credited, m.pend_d


def lag_seconds(r, zdem):
    """Lag of baro altitude behind DEM-at-GPS, from cross-correlating 1 Hz rates."""
    t = r["t"] - r["t"][0]
    tg = np.arange(0, t[-1], 1.0)
    a = np.gradient(np.interp(tg, t, r["alt"]))
    b = np.gradient(np.interp(tg, t, zdem))
    a -= a.mean()
    b -= b.mean()
    lags = np.arange(-5, 21)
    cc = [np.dot(a[max(L, 0):len(a) + min(L, 0)], b[max(-L, 0):len(b) - max(L, 0)]) for L in lags]
    k = int(np.argmax(cc))
    if 0 < k < len(cc) - 1:  # parabolic peak
        y0, y1, y2 = cc[k - 1], cc[k], cc[k + 1]
        return lags[k] + 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2)
    return float(lags[k])


def main(ref_path, paths, which=None, radius=45.0):
    ref = load(ref_path)
    cs = climbs(ref["d"], ref["alt"])
    i, j = cs[which] if which is not None else max(cs, key=lambda c: ref["alt"][c[1]] - ref["alt"][c[0]])
    L = ref["d"][j] - ref["d"][i]
    print(f"Reference climb in {ref_path}: {L:.0f} m, +{ref['alt'][j] - ref['alt'][i]:.0f} m baro, "
          f"bottom {ref['lat'][i]:.5f},{ref['lon'][i]:.5f}  top {ref['lat'][j]:.5f},{ref['lon'][j]:.5f}")
    p0 = (ref["lat"][i], ref["lon"][i])
    p1 = (ref["lat"][j], ref["lon"][j])

    pad = 0.01
    runs = []
    for p in [ref_path] + [q for q in paths if q != ref_path]:
        r = load(p)
        if r is None:
            continue
        near0 = dist_m(r["lat"], r["lon"], *p0) < radius
        near1 = dist_m(r["lat"], r["lon"], *p1) < radius
        if not near0.any() or not near1.any():
            continue
        runs.append((p, r))
    lat_all = np.concatenate([r["lat"] for _, r in runs])
    lon_all = np.concatenate([r["lon"] for _, r in runs])
    # DEM box around the climb's runs, trimmed to the local area to keep the tile count small
    box = (dist_m(lat_all, lon_all, *p0) < 15000)
    dem = DEM("3dep", lat_all[box].min() - pad, lat_all[box].max() + pad,
              lon_all[box].min() - pad, lon_all[box].max() + pad)

    print(f"\n{len(runs)} runs pass both ends of the climb\n")
    print(f"{'run':32s} {'date':10s} {'dir':3s} {'len':>5s} {'gain':>5s} {'grade':>6s} "
          f"{'online':>7s} {'baroCtr':>7s} {'DEM30':>7s} {'DEM50':>7s} {'Dgain':>5s} {'on/DEM':>7s} {'lag s':>6s}")
    rows = []
    for p, r in runs:
        local = dist_m(r["lat"], r["lon"], *p0) < 15000
        zdem = np.full_like(r["alt"], np.nan)
        zdem[local] = dem_profile(dem, r["lat"][local], r["lon"][local], r["d"][local])
        lag = lag_seconds({k: v[local] for k, v in r.items()}, zdem[local]) if local.sum() > 300 else np.nan
        d0 = dist_m(r["lat"], r["lon"], *p0)
        d1 = dist_m(r["lat"], r["lon"], *p1)
        # each pass: closest approach to bottom, then the next closest approach to top within 1.3 L
        k = 0
        while k < len(d0):
            if d0[k] < radius:
                seg = np.arange(k, len(d0))
                seg = seg[r["d"][seg] - r["d"][k] < 1.3 * L]
                kb = k + int(np.argmin(d0[k:seg[-1] + 1]))
                after = seg[seg > kb]
                if len(after) and d1[after].min() < radius:
                    kt = after[np.argmin(d1[after])]
                    seglen = r["d"][kt] - r["d"][kb]
                    if 0.85 * L < seglen < 1.15 * L:
                        on, pend = online_factor(r, kb, kt)
                        ctr = eff_factor(r["d"], r["alt"], kb, kt)
                        demf = eff_factor(r["d"], zdem, kb, kt)
                        demf50 = eff_factor(r["d"], zdem, kb, kt, half=25.0)
                        dgain = zdem[kt] - zdem[kb]
                        gain = r["alt"][kt] - r["alt"][kb]
                        date = __import__("datetime").date.fromtimestamp(r["t"][0]).isoformat()
                        name = p.split("/")[-1][:32]
                        print(f"{name:32s} {date} up  {seglen:5.0f} {gain:+5.0f} {100 * gain / seglen:5.1f}% "
                              f"{on:7.4f} {ctr:7.4f} {demf:7.4f} {demf50:7.4f} {dgain:+5.0f} {100 * (on / demf - 1):+6.2f}% {lag:6.1f}")
                        rows.append((on, ctr, demf, lag, gain / seglen))
                    k = kt + 1
                    continue
                k = kb + 1
                while k < len(d0) and d0[k] < radius:
                    k += 1
            else:
                k += 1
    rows = np.array(rows)
    if len(rows):
        rel = 100 * (rows[:, 0] / rows[:, 2] - 1)
        rel_c = 100 * (rows[:, 1] / rows[:, 2] - 1)
        print(f"\nonline vs DEM: mean {rel.mean():+.2f}%  sd {rel.std():.2f}%   "
              f"(centered baro vs DEM: mean {rel_c.mean():+.2f}%  sd {rel_c.std():.2f}%)")
        print(f"online factor across passes: mean {rows[:, 0].mean():.4f}  sd {100 * rows[:, 0].std() / rows[:, 0].mean():.2f}%")
        lags = rows[np.isfinite(rows[:, 3]), 3]
        print(f"baro lag vs DEM-at-GPS: median {np.median(lags):.1f} s  range {lags.min():.1f}..{lags.max():.1f}")


if __name__ == "__main__":
    which = int(sys.argv[1]) if sys.argv[1].isdigit() else None
    args = sys.argv[2:] if which is not None else sys.argv[1:]
    main(args[0], args[1:], which)
