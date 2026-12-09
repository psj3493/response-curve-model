"""Audit the raw logs one participant at a time.

The output keeps raw categorical values such as Bluetooth device names, so it must stay private.
Usage: python raw_audit.py RAW_ZIP QC_CSV OUT
"""

import os
import pickle
import sys
import zipfile
from multiprocessing import Pool

import numpy as np
import pandas as pd

ZIP, QC, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
TZ = 'Asia/Seoul'
CAT = [
    'screen_state',
    'battery_status',
    'network_type',
    'audio_isWiredHeadsetOn',
    'audio_isBluetoothHeadsetConnected',
    'audio_isBluetoothA2dpOutput',
    'audio_isSpeakerOn',
    'audio_ringerMode',
    'call_state',
    'activity_type',
    'activity_transition',
    'intervention_yn',
    'unlock',
]
# Physically plausible ranges (Android sensor units).
RANGE = {
    'battery': (0, 100),
    'lux': (0, 200000),
    'pressure': (800, 1100),
    'proximity': (0, 100),
    'activity_confidence': (0, 100),
    'audio_mediaVolume': (0, 30),
    'notif_count': (0, 10000),
}
qc = pd.read_csv(QC).set_index('participant')


def work(name):
    pid = name.split('_')[0]
    dev_file = name.split('_')[1][:-4]
    with zipfile.ZipFile(ZIP) as z, z.open(name) as f:
        df = pd.read_csv(f, encoding='utf-8-sig', low_memory=False)
    r = {'participant': pid, 'n_rows': len(df), 'n_cols': df.shape[1], 'columns': list(df.columns)}
    devs = df['device_id'].dropna().astype(str).unique()
    r['n_device_id'] = len(devs)
    r['device_matches_filename'] = bool(len(devs) == 1 and devs[0] == dev_file)
    ms = pd.to_numeric(df['timestamp_ms'], errors='coerce')
    r['ts_ms_missing'] = int(ms.isna().sum())
    d = ms.diff()
    r['ts_backward_n'] = int((d < 0).sum())
    r['ts_backward_max_sec'] = float(-d.min() / 1000) if (d < 0).any() else 0.0
    r['dup_rows'] = int(df.duplicated().sum())
    r['dup_ts_ms'] = int(ms.duplicated().sum())
    t_ms = pd.to_datetime(ms, unit='ms', utc=True).dt.tz_convert(TZ).dt.tz_localize(None)
    t_str = pd.to_datetime(df['timestamp'], errors='coerce')
    diff = (t_ms - t_str).dt.total_seconds().abs()
    r['ts_str_unparsed'] = int(t_str.isna().sum())
    r['ts_str_vs_ms_gt1s'] = int((diff > 1).sum())
    r['ts_str_vs_ms_median_diff_h'] = float(diff[diff > 1].median() / 3600) if (diff > 1).any() else 0.0
    ts = np.sort(t_ms.dropna().values)
    r['first'], r['last'] = str(pd.Timestamp(ts[0])), str(pd.Timestamp(ts[-1]))
    r['span_days'] = (ts[-1] - ts[0]) / np.timedelta64(1, 'D')
    g = np.diff(ts) / np.timedelta64(1, 's')
    big = g[g > 180]
    r['gaps_gt3min_n'] = int(len(big))
    r['gaps_gt3min_hours'] = float(big.sum() / 3600)
    r['gaps_gt1h_n'] = int((g > 3600).sum())
    r['max_gap_hours'] = float(g.max() / 3600)
    r['median_interval_sec'] = float(np.median(g))
    # Per-variable descriptive statistics.
    num, cat = {}, {}
    for c in df.columns:
        if c in ('device_id', 'timestamp', 'timestamp_ms'):
            continue
        s = df[c]
        if c in CAT or not pd.api.types.is_numeric_dtype(s):
            vc = s.dropna().astype(str).value_counts()
            cat[c] = {'nonnull': int(s.notna().sum()), 'vc': vc.head(30).to_dict(), 'n_unique': int(len(vc))}
        else:
            x = pd.to_numeric(s, errors='coerce').dropna()
            num[c] = {
                'nonnull': int(len(x)),
                'min': float(x.min()) if len(x) else np.nan,
                'max': float(x.max()) if len(x) else np.nan,
                'mean': float(x.mean()) if len(x) else np.nan,
                'p01': float(x.quantile(0.01)) if len(x) else np.nan,
                'p50': float(x.median()) if len(x) else np.nan,
                'p99': float(x.quantile(0.99)) if len(x) else np.nan,
            }
            if c in RANGE and len(x):
                lo, hi = RANGE[c]
                num[c]['out_of_range'] = int(((x < lo) | (x > hi)).sum())
    for k in ('acc', 'gravity'):
        a = df[[f'{k}_x', f'{k}_y', f'{k}_z']].apply(pd.to_numeric, errors='coerce').dropna()
        mag = np.sqrt((a**2).sum(axis=1))
        num[f'{k}_magnitude'] = {
            'nonnull': int(len(mag)),
            'p50': float(mag.median()) if len(mag) else np.nan,
            'out_of_range': int((mag > 80).sum()),
        }  # Above 8 g.
    r['num'], r['cat'] = num, cat
    # Screen sessions.
    sdf = pd.DataFrame({'t': t_ms, 's': df['screen_state']}).dropna().sort_values('t', kind='stable')
    starts, durs, ndup, start, nd = [], [], [], None, 0
    for t, st in zip(sdf['t'], sdf['s'].astype(str)):
        if st.endswith('SCREEN_ON'):
            if start is None:
                start, nd = t, 0
            elif (t - start).total_seconds() > 1:
                nd += 1  # Ignore duplicate sends at the same instant; ON again within a session = sign of a missed OFF.
        elif start is not None:
            starts.append(start)
            durs.append((t - start).total_seconds())
            ndup.append(nd)
            start = None
    ndup = np.array(ndup)
    durs = np.array(durs)
    # Time where screen sessions overlap collection gaps (no records > 3 min): may have been counted as 'on' while the device was off or the app stopped.
    gi = np.where(g > 180)[0]
    gs, ge = ts[gi], ts[gi + 1]
    ov = 0.0
    for a, d_ in zip(starts, durs):
        a = np.datetime64(a)
        b = a + np.timedelta64(int(d_ * 1000), 'ms')
        o = (np.minimum(ge, b) - np.maximum(gs, a)) / np.timedelta64(1, 's')
        ov += o[o > 0].sum()
    r['sess_min_in_gaps'] = float(ov / 60)
    # Minute table: screen-on seconds, collected flag (same rule as preprocessing: a record within +/-3 min of the minute center), part of a session > 2 h.
    d0 = pd.Timestamp(ts[0]).normalize()
    d1 = pd.Timestamp(ts[-1]).normalize() + pd.Timedelta(days=1)
    idx = pd.date_range(d0, d1, freq='1min', inclusive='left')
    n = len(idx)
    sec = np.zeros(n)
    seclong = np.zeros(n)
    secreon = np.zeros(n)
    for a, d_, nd in zip(starts, durs, ndup):
        a_s = (a - d0).total_seconds()
        b_s = min(a_s + d_, n * 60.0)
        for k in range(int(a_s // 60), int((b_s - 1e-9) // 60) + 1):
            v = min(b_s, (k + 1) * 60) - max(a_s, k * 60)
            if v > 0:
                sec[k] += v
                if d_ > 7200:
                    seclong[k] += v
                if nd > 0:
                    secreon[k] += v
    mid = (idx + pd.Timedelta(seconds=30)).values.astype('datetime64[ns]')
    pos = np.searchsorted(ts, mid)
    prev = ts[np.clip(pos - 1, 0, len(ts) - 1)]
    nxt = ts[np.clip(pos, 0, len(ts) - 1)]
    dist = np.minimum(
        np.abs((mid - prev) / np.timedelta64(1, 's')), np.abs((nxt - mid) / np.timedelta64(1, 's'))
    )
    col = dist <= 180
    m = pd.DataFrame(
        {
            'day': idx.normalize(),
            'sec': sec,
            'sec_nocol': sec * (~col),
            'sec_long': seclong,
            'sec_reon': secreon,
            'col': col,
        }
    )
    dd = (
        m.groupby('day')
        .agg(
            screen_min=('sec', 'sum'),
            screen_min_uncollected=('sec_nocol', 'sum'),
            screen_min_long2h=('sec_long', 'sum'),
            screen_min_reon=('sec_reon', 'sum'),
            collected_share=('col', 'mean'),
        )
        .reset_index()
    )
    for c in ('screen_min', 'screen_min_uncollected', 'screen_min_long2h', 'screen_min_reon'):
        dd[c] /= 60
    dd['participant'] = pid
    r['daily'] = dd
    r['n_sessions'] = len(durs)
    r['sess_gt2h'] = int((durs > 7200).sum())
    r['sess_gt4h'] = int((durs > 14400).sum())
    r['sess_max_h'] = float(durs.max() / 3600) if len(durs) else 0
    r['sess_median_sec'] = float(np.median(durs)) if len(durs) else np.nan
    r['sess_min_gt2h_total'] = float(durs[durs > 7200].sum() / 60)
    r['sess_gt2h_with_reon'] = int(((durs > 7200) & (ndup > 0)).sum())
    r['sess_le2h_with_reon'] = int(((durs <= 7200) & (ndup > 0)).sum())
    # Intervention-prompt records (intervention_yn) per date.
    iv = pd.Timestamp(qc.loc[pid, 'intervention_start'])
    m = df['intervention_yn'].notna()
    ivd = ((t_ms[m].dt.normalize() - iv).dt.days).value_counts().sort_index()
    r['iv_values'] = df.loc[m, 'intervention_yn'].astype(str).value_counts().to_dict()
    r['iv_by_tday'] = {int(k): int(v) for k, v in ivd.items()}
    # Number of log rows per date.
    r['rows_by_date'] = (
        t_ms.dt.normalize().value_counts().sort_index().rename(lambda x: str(x.date())).to_dict()
    )
    return r


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    names = sorted(zipfile.ZipFile(ZIP).namelist())
    assert all('/' not in n and n.endswith('.csv') for n in names)
    with Pool(3) as p:
        res = []
        for r in p.imap_unordered(work, names):
            print(r['participant'], r['n_rows'], flush=True)
            res.append(r)
    res.sort(key=lambda r: r['participant'])
    pickle.dump(res, open(os.path.join(OUT, 'raw_audit.pkl'), 'wb'))
