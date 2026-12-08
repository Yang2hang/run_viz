"""Parse a COROS (or any) running FIT file and compute effort metrics.

Effort model: Minetti et al. (2002) energy cost of running on a slope,
C(i) J/kg/m. Metabolic power = C(grade) * speed; GAP speed = power / C(0).
"""
import math, warnings
from datetime import timedelta
import numpy as np
import fitdecode

FLAT = 3.6
def cost(i):
    i = np.clip(i, -0.45, 0.45)
    return 155.4*i**5 - 30.4*i**4 - 43.3*i**3 + 46.3*i**2 + 19.5*i + 3.6

def rolling(a, w):
    """Centered rolling mean that ignores NaN; w = half-window in samples."""
    a = np.asarray(a, float); ok = ~np.isnan(a)
    c = np.concatenate([[0], np.cumsum(np.where(ok, a, 0))]); n = np.concatenate([[0], np.cumsum(ok)])
    i = np.arange(len(a)); lo = np.clip(i-w, 0, len(a)); hi = np.clip(i+w+1, 0, len(a))
    cnt = n[hi]-n[lo]
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.where(cnt > 0, (c[hi]-c[lo])/cnt, np.nan)

def read_fit(path):
    recs, laps, session, meta = [], [], {}, {}
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        with fitdecode.FitReader(path) as fr:
            for f in fr:
                if not isinstance(f, fitdecode.FitDataMessage): continue
                d = {x.name: x.value for x in f.fields}
                if f.name == 'record': recs.append(d)
                elif f.name == 'lap': laps.append(d)
                elif f.name == 'session': session = d
                elif f.name == 'file_id': meta['device'] = d.get('product_name') or d.get('manufacturer')
                elif f.name == 'activity' and d.get('local_timestamp') and d.get('timestamp'):
                    meta['utc_offset'] = (d['local_timestamp'].replace(tzinfo=None) - d['timestamp'].replace(tzinfo=None)).total_seconds()
    return recs, laps, session, meta

def analyse(path, lag_trim=60, recovery_max=90):
    recs, laps_raw, session, meta = read_fit(path)
    recs = [r for r in recs if r.get('timestamp') and r.get('distance') is not None]
    t0 = recs[0]['timestamp']
    g = lambda k: np.array([np.nan if r.get(k) is None else float(r[k]) for r in recs])
    t = np.array([(r['timestamp']-t0).total_seconds() for r in recs])
    d = g('distance'); hr = g('heart_rate')
    v = g('enhanced_speed'); v = np.where(np.isnan(v), g('speed'), v)
    alt = g('enhanced_altitude'); alt = np.where(np.isnan(alt), g('altitude'), alt)
    cad = g('cadence')*2; pw = g('power'); stride = g('step_length')/1000; eff = g('Effort Pace')
    lat = g('position_lat')*180/2**31; lon = g('position_long')*180/2**31
    # route as metres east/north of the start: shape only, no absolute location
    i0 = np.nanargmax(~np.isnan(lat)) if np.any(~np.isnan(lat)) else 0
    x = (lon-lon[i0])*111320*math.cos(math.radians(lat[i0] if not np.isnan(lat[i0]) else 0)); y = (lat-lat[i0])*110540
    # smoothing (1 Hz data; altitude has 1 m resolution, so smooth it hard)
    vs = rolling(v, 5)
    alt_s = rolling(rolling(alt, 15), 15)
    n = len(t); grade = np.zeros(n); k = 10
    for i in range(n):
        a, b = max(0, i-k), min(n-1, i+k)
        dd = d[b]-d[a]
        if dd > 15 and not np.isnan(alt_s[a]) and not np.isnan(alt_s[b]):
            grade[i] = (alt_s[b]-alt_s[a])/dd
    grade = np.clip(rolling(grade, 5), -0.25, 0.25)
    power_kg = cost(grade)*vs                       # W/kg
    gap = power_kg/FLAT                             # m/s on the flat
    dd = np.diff(d, prepend=d[0]); dt = np.diff(t, prepend=t[0])
    moving = (dt > 0) & (dt <= 3)                   # skip pause gaps
    resume = np.maximum.accumulate(np.where(dt > 3, t, 0.0))   # time the watch last restarted after a pause
    # ---- laps ----
    starts = [(l['start_time']-t0).total_seconds() for l in laps_raw] + [t[-1]+1]
    lap_idx = np.searchsorted(starts, t, side='right')-1
    laps = []
    for j, L in enumerate(laps_raw):
        idx = np.where(lap_idx == j)[0]
        timer = L.get('total_timer_time') or 0
        kind = 'recovery' if timer <= recovery_max else 'work'
        steady = idx[(t[idx]-starts[j] >= lag_trim) & (t[idx]-resume[idx] >= lag_trim)] if kind == 'work' and timer > 3*lag_trim else idx
        m = steady[moving[steady]]
        E = float(np.sum(cost(grade[m])*dd[m])); T = float(np.sum(dt[m])); D = float(np.sum(dd[m]))
        laps.append(dict(n=j+1, kind=kind, start=starts[j], t0=float(t[idx[0]]), t1=float(t[idx[-1]]),
            d0=float(d[idx[0]]), d1=float(d[idx[-1]]),
            dist=L.get('total_distance'), timer=timer,
            pace=1000*timer/L['total_distance'] if L.get('total_distance') else None,
            pace_s=1000*T/D if D else None, gap_s=1000*T/(E/FLAT) if E else None,
            hr=float(np.nanmean(hr[m])) if len(m) else None, hr_lap=L.get('avg_heart_rate'), hr_max=L.get('max_heart_rate'),
            gain=L.get('total_ascent'), loss=L.get('total_descent'),
            power=L.get('avg_power'), cad=(L.get('avg_running_cadence') or 0)*2 or None,
            effort_s=1000/float(np.nanmean(eff[m])) if len(m) and np.any(~np.isnan(eff[m])) else None,
            mid_t=float(np.mean(t[m])) if len(m) else None,
            paused=float(L.get('total_elapsed_time', timer)-timer)))
    # warm-up / cool-down: first / last long laps clearly slower than the work median
    work = [l for l in laps if l['kind'] == 'work']
    if len(work) >= 3:
        med = float(np.median([l['pace'] for l in work]))
        if work[0]['pace'] > med*1.12: work[0]['kind'] = 'warmup'
        if work[-1]['pace'] > med*1.12: work[-1]['kind'] = 'cooldown'
    series = dict(t=t, d=d, hr=hr, v=vs, pace_raw=v, alt=alt, alt_s=alt_s, grade=grade, gap=gap, wkg=power_kg,
                  cad=cad, power=pw, stride=stride, effort=eff, x=x, y=y, lap=lap_idx)
    return dict(series=series, laps=laps, session=session, meta=meta, start=t0)

def fit_laps(laps, key='gap_s', kinds=('work',)):
    """HR = a + b*speed + c*minutes (speed from `key`); returns coefficients and R^2 of both models."""
    L = [l for l in laps if l['kind'] in kinds and l[key] and l['hr']]
    s = np.array([1000/l[key] for l in L]); h = np.array([l['hr'] for l in L]); m = np.array([l['mid_t']/60 for l in L])
    out = {}
    for name, X in (('speed', np.c_[np.ones_like(s), s]), ('speed_time', np.c_[np.ones_like(s), s, m])):
        if len(L) <= X.shape[1]: continue
        coef, *_ = np.linalg.lstsq(X, h, rcond=None)
        res = h - X@coef; r2 = 1 - res.var()/h.var()
        out[name] = dict(coef=coef.tolist(), r2=float(r2))
    return out
