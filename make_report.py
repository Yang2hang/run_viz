"""Build an interactive HTML report from a running FIT file.

usage: python make_report.py path/to/run.fit [-o out.html] [--name "Lunch Run"]
"""
import argparse, json, math, os, re
from datetime import timedelta
import numpy as np
from fitrun import analyse, rolling

HERE = os.path.dirname(os.path.abspath(__file__))
mmss = lambda s: f"{int(s//60)}:{int(round(s % 60)):02d}".replace(':60', ':59') if s else '–'

def r(a, nd=0, lo=None, hi=None):
    out = []
    for x in a:
        if x is None or (isinstance(x, float) and math.isnan(x)) or (lo is not None and x < lo) or (hi is not None and x > hi):
            out.append(None)
        else:
            out.append(round(float(x), nd) if nd else int(round(x)))
    return out

def pace_of(v):  # m/s -> s/km, null when slower than 12:00/km
    v = np.asarray(v, float)
    with np.errstate(divide='ignore', invalid='ignore'):
        return np.where(v > 1000/720, 1000/v, np.nan)

def findings(laps, units='imperial'):
    imp = units == 'imperial'
    PU = '/mi' if imp else '/km'; EU = 'ft' if imp else 'm'
    pc = lambda v: v*1.609344 if imp else v          # s/km -> s/mi
    el = lambda v: round(v*3.28084) if imp else v     # m -> ft
    work = [l for l in laps if l['kind'] == 'work' and l['gap_s'] and l['hr']]
    out, head = [], None
    for l in laps:
        l['mpb'] = round(1000/l['gap_s']*60/l['hr'], 3) if l['gap_s'] and l['hr'] else None
    if len(work) >= 3:
        first, peak = work[0], max(work, key=lambda l: l['hr'])
        upto = work[:work.index(peak)+1]
        gaps = [l['gap_s'] for l in upto]
        dhr = peak['hr'] - first['hr']
        if dhr >= 5 and max(gaps) - min(gaps) <= 25:
            head = f"Effort held steady across the reps; heart rate climbed {dhr:.0f} bpm"
            out.append(f"From rep 1 to rep {work.index(peak)+1}, GAP stayed between {mmss(pc(min(gaps)))} and {mmss(pc(max(gaps)))} {PU}, "
                       f"but heart rate rose from {first['hr']:.0f} to {peak['hr']:.0f} bpm. Distance per heartbeat fell from "
                       f"{el(first['mpb']) if not imp else first['mpb']*3.28084:.2f} to {el(peak['mpb']) if not imp else peak['mpb']*3.28084:.2f} {EU} ({(peak['mpb']/first['mpb']-1)*100:+.0f}%)".replace('-', '−') + f": cumulative fatigue and cardiac drift.")
        hill = max(work, key=lambda l: abs(l['pace_s']-l['gap_s']))
        if abs(hill['pace_s']-hill['gap_s']) >= 10:
            out.append(f"Lap {hill['n']} (rep {work.index(hill)+1}) looks {'slow' if hill['pace_s'] > hill['gap_s'] else 'fast'} at {mmss(pc(hill['pace_s']))} {PU}, but with "
                       f"+{el(hill['gain'])}/−{el(hill['loss'])} {EU} its GAP was {mmss(pc(hill['gap_s']))} {PU}, "
                       f"{'one of the hardest reps' if hill['gap_s'] <= sorted(l['gap_s'] for l in work)[len(work)//2] else 'an ordinary effort'}.")
        paused = [l for l in work if l['paused'] >= 15]
        if paused:
            out.append("Watch paused inside " + ", ".join(f"lap {l['n']} ({l['paused']:.0f} s)" for l in paused) +
                       ". Heart rate drops during a pause, so those laps read low; the 60 s after each restart are left out of lap averages.")
        both = [l for l in work if l['effort_s']]
        if both:
            diff = np.mean([abs(l['gap_s']-l['effort_s']) for l in both])
            down = [l for l in both if (l['loss'] or 0) - (l['gain'] or 0) >= 15]
            s = f"Our GAP and the watch’s own Effort Pace differ by {pc(diff):.0f} s{PU} on average across the reps"
            if down: s += "; the biggest gaps are on net-downhill laps, where COROS gives less credit for descending"
            out.append(s + ".")
    return head, out

def build(fit, name=None, units='imperial'):
    R = analyse(fit)
    S, laps, ses, meta = R['series'], R['laps'], R['session'], R['meta']
    head, notes = findings(laps, units)
    local = R['start'] + timedelta(seconds=meta.get('utc_offset', 0))
    work = [l for l in laps if l['kind'] == 'work']
    data = dict(
        name=name or os.path.splitext(os.path.basename(fit))[0].split('-', 1)[-1].replace('_', ' '),
        when=local.strftime('%a %-d %b %Y, %H:%M'), device=meta.get('device') or '',
        headline=head, notes=notes, units=units,
        totals=dict(dist=ses.get('total_distance'), timer=ses.get('total_timer_time'), elapsed=ses.get('total_elapsed_time'),
                    hr=ses.get('avg_heart_rate'), hrmax=ses.get('max_heart_rate'), gain=ses.get('total_ascent'),
                    loss=ses.get('total_descent'), temp=ses.get('avg_temperature'), power=ses.get('avg_power')),
        reps=dict(n=len(work), gap=float(np.mean([l['gap_s'] for l in work])) if work else None),
        laps=[{k: (round(v, 3) if isinstance(v, float) else v) for k, v in l.items()} for l in laps],
        s=dict(t=r(S['t']), d=r(S['d'], 1), hr=r(S['hr']), pace=r(pace_of(S['v'])), gap=r(pace_of(S['gap'])),
               eff=r(pace_of(rolling(S['effort'], 5))), alt=r(S['alt_s'], 1), grade=r(S['grade']*100, 1), cad=r(S['cad']),
               power=r(S['power']), stride=r(S['stride'], 2), x=r(S['x'], 1), y=r(S['y'], 1), lap=r(S['lap'])))
    tpl = open(os.path.join(HERE, 'template.html'), encoding='utf-8').read()
    js = json.dumps(data, separators=(',', ':')).replace('</', '<\\/')
    return tpl.replace('/*DATA*/null', js).replace('<!--PLOTLY-->', plotly_tag()), data

CDN = '<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>'
def plotly_tag():
    """Embed plotly.js from the `plotly` Python package so the report works offline
    and in viewers that block outside scripts; fall back to the CDN."""
    try:
        import plotly
        path = os.path.join(os.path.dirname(plotly.__file__), 'package_data', 'plotly.min.js')
        js = open(path, encoding='utf-8').read()
        return '<script>' + js.replace('</script', '<\\/script') + '</script>'
    except Exception:
        print('note: plotly package not found; the report will load Plotly from the internet')
        return CDN

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('fit'); ap.add_argument('-o', '--out'); ap.add_argument('--name'); ap.add_argument('--units', choices=['imperial', 'metric'], default='imperial')
    a = ap.parse_args()
    html, data = build(a.fit, a.name, a.units)
    out = a.out or os.path.splitext(os.path.basename(a.fit))[0] + '.html'
    open(out, 'w', encoding='utf-8').write(html)
    print('wrote', out, f'({len(html)//1024} KB)'); print(data['headline']); [print('-', n) for n in data['notes']]
