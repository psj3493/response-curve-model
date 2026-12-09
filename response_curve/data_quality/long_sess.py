"""Characterize screen sessions longer than 2 hours.

Usage: python long_sess.py RAW_ZIP OUT_CSV
"""

import sys
import zipfile
from multiprocessing import Pool

import numpy as np
import pandas as pd

ZIP, OUT = sys.argv[1], sys.argv[2]


def work(name):
    with zipfile.ZipFile(ZIP) as z, z.open(name) as f:
        df = pd.read_csv(
            f,
            encoding='utf-8-sig',
            low_memory=False,
            usecols=['timestamp_ms', 'screen_state', 'top_app', 'battery_status', 'notif_count'],
        )
    df['t'] = (
        pd.to_datetime(df.timestamp_ms, unit='ms', utc=True).dt.tz_convert('Asia/Seoul').dt.tz_localize(None)
    )
    df = df.sort_values('t', kind='stable')
    s = df[df.screen_state.notna()]
    out = []
    start = None
    for t, st in zip(s.t, s.screen_state.astype(str)):
        if st.endswith('SCREEN_ON'):
            if start is None:
                start = t
        elif start is not None:
            dur = (t - start).total_seconds()
            if dur > 7200:
                out.append((start, t, dur))
            start = None
    app = df[df.top_app.notna()][['t', 'top_app']]
    bat = df[df.battery_status.notna()][['t', 'battery_status']]
    rows = []
    for a, b, dur in out:
        w = app[(app.t >= a) & (app.t <= b)]
        prevb = bat[bat.t <= a].battery_status.iloc[-1] if (bat.t <= a).any() else None
        bw = bat[(bat.t >= a) & (bat.t <= b)].battery_status
        last_app = (b - w.t.max()).total_seconds() / 60 if len(w) else dur / 60
        rows.append(
            {
                'participant': name[:4],
                'start': a,
                'dur_min': dur / 60,
                'start_hour': a.hour,
                'n_app_events': len(w),
                'n_app_switch': int((w.top_app != w.top_app.shift()).sum()),
                'charging': (prevb == 'CHARGING') or (bw == 'CHARGING').any(),
                'min_after_last_app': last_app,
            }
        )
    return rows


if __name__ == '__main__':
    names = sorted(zipfile.ZipFile(ZIP).namelist())
    with Pool(3) as p:
        res = sum(p.map(work, names), [])
    df = pd.DataFrame(res)
    df.to_csv(OUT, index=False, encoding='utf-8-sig')
    df['idle_tail_share'] = df.min_after_last_app / df.dur_min
    print(df.describe().T)
    print('charging', df.charging.mean(), 'night(0-6)', df.start_hour.between(0, 5).mean())
    print('min weighted idle tail share', (df.min_after_last_app.sum() / df.dur_min.sum()))
    print('no app events', (df.n_app_events == 0).mean())
