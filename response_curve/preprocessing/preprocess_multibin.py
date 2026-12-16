"""Turn raw usage logs into hourly features and daily targets.

Usage: python preprocess_multibin.py INPUT_CSV_OR_DIR OUT [--npz]
"""

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd

TZ = 'Asia/Seoul'
SHORT_CHECK_SEC = 10
GAP_SEC = 180
INPUT_INT_DAYS = 7  # Intervention days 0-6 = input.
HOURS = [1]  # Default 1 hour. change with --hours 1,2,3,6 or --hours all.

# Model input features (8 numeric).
STEP_FEATURES = [
    'usage_min',
    'n_sessions',
    'n_short_checks',
    'hedonic_min',
    'tod_sin',
    'tod_cos',
    'is_weekend',
    'is_intervention',
]
# Reference columns (not model inputs).
APP_COLS = ['top_app', 'top_app_min', 'top_app_category']
EXTRA_COLS = ['max_session_min', 'n_intervention_prompts', 'bin_hours']

# App categories.
# Depending on the logger version, apps are recorded by package name or by display name, so both are listed.
# The Korean entries below are app display names exactly as logged on Korean-language devices (data values, keep as is).
# Apps not in the list -> keyword rules -> otherwise 'other' (listed in the QC sheet).
APP_CATEGORY = {
    'launcher': ['One UI 홈', 'com.sec.android.app.launcher'],
    'sns': [
        'Instagram',
        'com.instagram.android',
        'X',
        'Twitter',
        'com.twitter.android',
        'Threads',
        'com.instagram.barcelona',
        'Discord',
        'com.discord',
        '에브리타임',
        'com.everytime.v2',
        '캠퍼스픽',
        'com.vinulabs.campuspick',
        'BAND',
        'com.facebook.katana',
        'xyz.blueskyweb.app',
        'jp.co.applibros.alligatorxx',
        'mobi.jackd.android',
        'com.blued.international',
        'TikTok',
    ],
    'video': [
        'YouTube',
        'com.google.android.youtube',
        'SOOP',
        '치지직',
        'com.disney.disneyplus',
        'Netflix',
        'TVING',
        '쿠팡플레이',
        'laftel.net.laftel',
        'com.crunchyroll.crunchyroid',
    ],
    'content': [
        '크랙',
        'com.wrtn.character',
        '네이버 웹툰',
        'com.nhn.android.webtoon',
        '카카오페이지',
        '카카오웹툰',
        'com.novelpia.android.me',
        '문피아',
        'com.munpia.creator',
        '시리즈',
        'com.nhn.android.nbooks',
        'com.topco.toptoon.google.re',
        'ai.frontia.app',
        '프론티아',
        'Tikita',
        'ai.tikita.tikita_mobile',
        'zone.namo.etarbom',
        'online.laboon.return1990',
    ],
    'game': ['com.gearpaw.defenders.td.game'],
    'music_audio': [
        'YouTube Music',
        'com.google.android.apps.youtube.music',
        'Sound Connect',
        'Galaxy Buds3 Pro',
        '음성 녹음',
        'com.sec.android.app.voicenote',
    ],
    'communication': [
        '카카오톡',
        '메시지',
        '통화',
        '전화',
        'Gmail',
        'com.google.android.gm',
        'org.telegram.messenger',
        'com.facebook.orca',
        'com.samsung.android.app.contacts',
        '통화 설정',
        '통역',
        'com.microsoft.office.outlook',
        'com.samsung.android.email.provider',
    ],
    'browser_search': [
        'Google',
        'com.google.android.googlequicksearchbox',
        '삼성 브라우저',
        'com.sec.android.app.sbrowser',
        'Chrome',
        'com.android.chrome',
        'NAVER',
        'com.nhn.android.search',
        'ai.x.grok',
        'com.google.android.apps.bard',
        'com.naver.labs.translator',
        '빅스비',
    ],
    'shopping_food': [
        '쿠팡',
        'com.coupang.mobile',
        '당근',
        'com.towneers.www',
        '무신사',
        '배달의민족',
        '땡겨요',
        '마이맥날',
        "McDonald's",
        'com.mcdonalds.mobileapp',
        'com.dbs.kurly.m2',
        'com.elz.secondhandstore',
        'kr.co.quicket',
        'com.navercorp.ncp.sell',
        'com.cultureland.ver2',
        '하우머치',
        'fac.doodle.howmuch',
        'com.markmount.wadiz',
        'CGV',
        'co.kr.cgv.cjcgv',
        'com.cgv.android.movieapp',
        'com.megabox.mop',
        'kr.co.lottecinema.lcm',
        'kr.co.ticketlink.cne',
        'kr.co.ticketbay.mobile',
        'NOL(야놀자)',
        'com.cultsotry.yanolja.nativeapp',
        'uplus.membership',
    ],
    'finance': [
        '토스',
        'viva.republica.toss',
        'KB Pay',
        'KB스타뱅킹',
        'com.kbstar.kbbank',
        'com.kbcard.cxh.appcard',
        '하나증권V',
        'com.hanasec.pro',
        'com.hanabank.oqf',
        'com.kebhana.hanapush',
        '네이버페이',
        '카카오페이',
        'com.kakaopay.app',
        'com.kakaobank.channel',
        'com.shinhan.sbanking',
        'com.shinhan.o2o',
        '우리WON뱅킹',
        'com.nonghyup.nhallonebank',
        'com.btckorea.bithumb',
        'com.nhnent.payapp',
        '비플페이',
        'com.bizplay.bizzeropay',
        '삼성 월렛',
        'com.yuanta.tradars',
        'gov.sejong.yeominpay',
        'co.jobis.szs',
        'com.funderful_app_new',
    ],
    'transport_map': [
        'com.astroframe.seoulbus',
        '카카오버스',
        '카카오 T',
        'com.kakao.taxi',
        '티머니GO',
        'kr.co.tmoney.tia',
        '네이버지도',
        'com.nhn.android.nmap',
        'io.gbike.gcooter',
        'com.korail.talk',
        'com.essetel.duruta.client',
        'com.swallaby.walkon',
    ],
    'productivity_util': [
        '시계',
        'com.google.android.deskclock',
        '캘린더',
        'com.samsung.android.app.notes',
        '카메라',
        '갤러리',
        '포토 에디터',
        'com.google.android.photopicker',
        '삼성 캡처',
        '내 파일',
        'com.google.android.documentsui',
        'com.sec.android.app.popupcalculator',
        '날씨',
        'com.microsoft.office.officehubrow',
        'com.microsoft.office.powerpoint',
        'com.microsoft.skydrive',
        'kr.ac.hallym',
        'kr.ac.cnu.mobile',
        'kr.co.ideatec.ionepass',
        'com.albamon.app',
        'kr.co.lawcompany.lawtalk',
        'kr.go.minwon.m',
        'kr.go.nts.android',
        'com.android.printspooler',
        '스마트 뷰',
        '코스모스',
        '삼성 뉴스',
    ],
    'system': [
        'Google Play 스토어',
        'Google Play 서비스',
        '설정',
        'Android 시스템',
        '권한 관리자',
        'IntentResolver',
        '삼성 패스 자동 입력',
        'PASS',
        '인증서 관리자',
        '삼성 계정',
        '재난문자',
        'Research Logger',
        'kr.co.lylstudio.httpsguard',
        'kr.co.symtra.hluid',
        'Proton VPN',
        'ch.protonvpn.android',
        'AhnLab V3 Mobile Plus',
        'com.lguplus.mobile.cs',
        'com.lguplus.smartotp',
        'U+one',
        'com.sk.redconnect',
        '패키지 설치 프로그램',
        'com.samsung.a100hz',
        '퍼스널 데이터 인텔리전스',
        '배경화면 및 스타일',
        'com.google.android.captiveportallogin',
        'com.samsung.android.app.tips',
        'com.microsoft.appmanager',
        'com.sampleapp',
    ],
}
APP2CAT = {a: c for c, apps in APP_CATEGORY.items() for a in apps}
KEYWORD_RULES = [  # (keywords, category) -- for apps not in the list; Korean keywords match Korean app names.
    (('bank', 'pay', 'card', '증권', '뱅킹', '페이', 'stock'), 'finance'),
    (('webtoon', '웹툰', 'novel', 'toon'), 'content'),
    (('game', '.td.'), 'game'),
    (('youtube', 'video', 'tv', 'netflix'), 'video'),
    (('music', 'melon', 'genie', 'spotify'), 'music_audio'),
    (('map', 'bus', 'taxi', '지도', '버스'), 'transport_map'),
    (('shop', 'mall', 'coupang', '쇼핑', '배달'), 'shopping_food'),
    (('talk', 'messenger', 'mail', '메신저'), 'communication'),
    (('browser', 'search', 'chrome'), 'browser_search'),
    (('samsung.android', 'android.', 'google.android', '설정', '시스템'), 'system'),
]
CATEGORIES = list(APP_CATEGORY.keys()) + ['other']
HEDONIC_CATS = {'sns', 'video', 'content', 'game'}  # Habitual / hedonic use.


def categorize(app):
    if not isinstance(app, str):
        return 'unknown'
    if app in APP2CAT:
        return APP2CAT[app]
    low = app.lower()
    for kws, cat in KEYWORD_RULES:
        if any(k in low for k in kws):
            return cat
    return 'other'


# Basic processing.
def load(path, h0):
    df = pd.read_csv(path, encoding='utf-8-sig', low_memory=False)
    df['ts'] = pd.to_datetime(df['timestamp_ms'], unit='ms', utc=True).dt.tz_convert(TZ).dt.tz_localize(None)
    df = df.sort_values('ts', kind='stable').reset_index(drop=True)
    df['ts_day'] = df['ts'] - pd.Timedelta(hours=h0)
    return df


def build_sessions(df):
    s = df.loc[df['screen_state'].notna(), ['ts', 'screen_state']]
    out, start, dup, orphan = [], None, 0, 0
    for t, st in zip(s['ts'], s['screen_state']):
        if str(st).endswith('SCREEN_ON'):
            if start is None:
                start = t
            else:
                dup += 1
        elif start is not None:
            out.append((start, t))
            start = None
        else:
            orphan += 1
    ss = pd.DataFrame(out, columns=['start', 'end'])
    ss['dur_sec'] = (ss['end'] - ss['start']).dt.total_seconds()
    ss['short_check'] = ss['dur_sec'] < SHORT_CHECK_SEC
    return ss, {
        'screen_on_dup_ignored': dup,
        'screen_off_orphan_ignored': orphan,
        'unclosed_session_dropped': int(start is not None),
    }


def hedonic_share(df, ss, days, h0):
    """Share of SNS/video use in the preintervention period (relative to app use excluding the home screen)"""
    ap = df.loc[df['top_app'].notna(), ['ts', 'top_app']].reset_index(drop=True)
    ts = ap['ts'].values
    sh = pd.Timedelta(hours=h0)
    hed = app = 0.0
    last, j = None, 0
    for a, b in zip(ss['start'], ss['end']):
        while j < len(ap) and ts[j] < np.datetime64(a):
            last = ap.at[j, 'top_app']
            j += 1
        cur, ct = last, a
        segs = []
        while j < len(ap) and ts[j] <= np.datetime64(b):
            t, x = ap.at[j, 'ts'], ap.at[j, 'top_app']
            if t > ct:
                segs.append((ct, t, cur))
            cur, ct, last = x, max(t, ct), x
            j += 1
        if b > ct:
            segs.append((ct, b, cur))
        if (a - sh).normalize() not in days:
            continue
        for s0, s1, x in segs:
            dur = (s1 - s0).total_seconds()
            c = categorize(x)
            if c in ('launcher', 'unknown'):
                continue
            app += dur
            if c in HEDONIC_CATS:
                hed += dur
    return hed / app if app else np.nan


def app_minutes(df, ss):
    """Long table splitting in-session app use into 1-minute bins: minute, app, category, sec"""
    ap = df.loc[df['top_app'].notna(), ['ts', 'top_app']].reset_index(drop=True)
    ts = ap['ts'].values
    rows, last, j = [], None, 0
    for a, b in zip(ss['start'], ss['end']):
        while j < len(ap) and ts[j] < np.datetime64(a):
            last = ap.at[j, 'top_app']
            j += 1
        cur, ct = last, a
        segs = []
        while j < len(ap) and ts[j] <= np.datetime64(b):
            t, x = ap.at[j, 'ts'], ap.at[j, 'top_app']
            if t > ct:
                segs.append((ct, t, cur))
            cur, ct, last = x, max(t, ct), x
            j += 1
        if b > ct:
            segs.append((ct, b, cur))
        for s0, s1, x in segs:
            m0 = s0.floor('min')
            while m0 < s1:
                m1 = m0 + pd.Timedelta(minutes=1)
                sec = (min(s1, m1) - max(s0, m0)).total_seconds()
                if sec > 0:
                    rows.append((m0, x if isinstance(x, str) else '(unknown)', sec))
                m0 = m1
    am = pd.DataFrame(rows, columns=['minute', 'app', 'sec'])
    am = am.groupby(['minute', 'app'], as_index=False)['sec'].sum()
    am['category'] = am['app'].map(lambda x: 'unknown' if x == '(unknown)' else categorize(x))
    return am


def minute_table(df, ss, h0):
    sh = pd.Timedelta(hours=h0)
    d0 = df['ts_day'].min().normalize() + sh
    d1 = df['ts_day'].max().normalize() + pd.Timedelta(days=1) + sh
    idx = pd.date_range(d0, d1, freq='1min', inclusive='left')
    sec = np.zeros(len(idx))
    total = len(idx) * 60
    for a, b in zip(ss['start'], ss['end']):
        a_s = max((a - d0).total_seconds(), 0.0)
        b_s = min((b - d0).total_seconds(), total)
        if b_s <= a_s:
            continue
        for k in range(int(a_s // 60), int((b_s - 1e-9) // 60) + 1):
            sec[k] += min(b_s, (k + 1) * 60) - max(a_s, k * 60)
    m = pd.DataFrame({'minute': idx, 'screen_sec': sec})
    m['day'] = (m['minute'] - sh).dt.normalize()
    m['mod'] = ((m['minute'] - sh) - m['day']).dt.total_seconds().astype(
        int
    ) // 60  # Minute of the day from day start (0-1439).
    m['hour'] = m['minute'].dt.hour

    # Session-start information (attributed to the minute in which the session started).
    sm = ss['start'].dt.floor('min')
    m['n_sessions'] = m['minute'].map(sm.value_counts()).fillna(0).astype(int)
    m['n_short_checks'] = m['minute'].map(sm[ss['short_check']].value_counts()).fillna(0).astype(int)
    m['max_session_sec'] = m['minute'].map(ss.groupby(sm)['dur_sec'].max()).fillna(0)
    # Number of intervention prompts (intervention_yn).
    if 'intervention_yn' in df:
        iv = df.loc[df['intervention_yn'].notna(), 'ts'].dt.floor('min').value_counts()
        m['n_iv'] = m['minute'].map(iv).fillna(0).astype(int)
    else:
        m['n_iv'] = 0
    # Missing collection.
    rec = df['ts'].values.astype('datetime64[ns]')
    mid = (m['minute'] + pd.Timedelta(seconds=30)).values.astype('datetime64[ns]')
    pos = np.searchsorted(rec, mid)
    prev = rec[np.clip(pos - 1, 0, len(rec) - 1)]
    nxt = rec[np.clip(pos, 0, len(rec) - 1)]
    dist = np.minimum(
        np.abs((mid - prev) / np.timedelta64(1, 's')), np.abs((nxt - mid) / np.timedelta64(1, 's'))
    )
    m['collected'] = (dist <= GAP_SEC).astype(int)
    # Drop partial days at both ends created by shifting the day boundary.
    cov = m.groupby('day')['collected'].mean()
    full = cov[cov >= 0.5].index
    return m[(m['day'] >= full.min()) & (m['day'] <= full.max())].reset_index(drop=True)


def intervention_start(df, m, pid, schedule, baseline_days, h0):
    if schedule is not None and pid in schedule.index:
        return pd.to_datetime(schedule.loc[pid, 'intervention_start']).normalize(), 'schedule'
    if 'intervention_yn' in df and df['intervention_yn'].notna().any():
        f = df[df['intervention_yn'].astype(str).str.upper().isin(['Y', '1', 'TRUE', '1.0'])]
        if len(f):
            return f['ts_day'].min().normalize(), 'intervention_yn'
    return m['day'].min() + pd.Timedelta(days=baseline_days), f'assumed (first day + {baseline_days} days)'


# Daily table and targets.
def build_daily(m, int_start, t_lo, t_hi):
    g = m.groupby('day')
    d = pd.DataFrame(
        {
            'screen_min': g['screen_sec'].sum() / 60,
            'n_sessions': g['n_sessions'].sum(),
            'n_short_checks': g['n_short_checks'].sum(),
            'n_intervention_prompts': g['n_iv'].sum(),
            'collected_share': g['collected'].mean(),
        }
    ).reset_index()
    d['date'] = d['day'].dt.strftime('%Y-%m-%d')
    d['weekday'] = d['day'].dt.day_name().str[:3]
    d['is_weekend'] = d['day'].dt.dayofweek.isin([5, 6]).astype(int)
    d['study_day'] = (d['day'] - d['day'].min()).dt.days + 1
    d['t_intervention_day'] = (d['day'] - int_start).dt.days
    d['is_intervention'] = (d['t_intervention_day'] >= 0).astype(int)
    t = d['t_intervention_day']
    d['role'] = np.select([t < INPUT_INT_DAYS, (t >= t_lo) & (t <= t_hi)], ['input', 'target'], 'unused')
    d['day_ok'] = (d['collected_share'] >= 0.9).astype(int)
    return d


def build_target(pid, d, int_start, t_lo, t_hi):
    """y = daily total usage for every day. `role` distinguishes preintervention / early intervention / late intervention"""
    y = d[
        [
            'date',
            'weekday',
            'study_day',
            't_intervention_day',
            'is_intervention',
            'role',
            'screen_min',
            'day_ok',
        ]
    ].copy()
    y = y.rename(columns={'screen_min': 'y_daily_total_min', 'day_ok': 'mask'})
    y['y_daily_total_min'] = y['y_daily_total_min'].round(2)
    y.loc[y['mask'] == 0, 'y_daily_total_min'] = np.nan
    y.insert(0, 'participant', pid)
    return y.reset_index(drop=True)


HORIZON = 3  # Forecast horizon (days): origin d -> daily total usage on day d+HORIZON. change with --horizon.


def ycol():
    return f'y_d{HORIZON}_total_min'


def build_next7(pid, y):
    """For every origin d, target y = daily total usage on day d+HORIZON. 1 row = 1 forecast sample"""
    v = y['y_daily_total_min'].values
    dates = y['date'].values
    rows = []
    for i in range(len(y)):
        j = i + HORIZON
        rows.append(
            {
                'participant': pid,
                'cutoff_date': dates[i],
                'cutoff_study_day': y['study_day'].iat[i],
                'cutoff_t_intervention_day': y['t_intervention_day'].iat[i],
                'target_date': dates[j] if j < len(y) else None,
                'target_study_day': y['study_day'].iat[j] if j < len(y) else np.nan,
                'target_t_intervention_day': y['t_intervention_day'].iat[j] if j < len(y) else np.nan,
                ycol(): v[j] if j < len(y) else np.nan,
                'y_mask': int(j < len(y) and not np.isnan(v[j])),
                'is_main_sample': int(y['t_intervention_day'].iat[i] == INPUT_INT_DAYS - 1),
            }
        )
    return pd.DataFrame(rows)


# h-hour step input.
def build_steps(pid, m, d, h, am):
    inp_days = d[
        [
            'day',
            'date',
            'study_day',
            't_intervention_day',
            'role',
            'is_weekend',
            'is_intervention',
            'day_ok',
            'screen_min',
        ]
    ].copy()
    inp_days['y_daily_total_min'] = inp_days['screen_min'].where(inp_days['day_ok'] == 1)
    inp_days = inp_days.drop(columns='screen_min')
    mm = m[m['day'].isin(inp_days['day'])].copy()
    bw = h * 60
    mm['slot'] = mm['mod'] // bw
    g = mm.groupby(['day', 'slot'])
    s = pd.DataFrame(
        {
            'usage_min': g['screen_sec'].sum() / 60,
            'n_sessions': g['n_sessions'].sum(),
            'n_short_checks': g['n_short_checks'].sum(),
            'max_session_min': g['max_session_sec'].max() / 60,
            'n_intervention_prompts': g['n_iv'].sum(),
            'collected_share': g['collected'].mean(),
            'n_minutes': g.size(),
        }
    ).reset_index()
    s['bin_hours'] = s['n_minutes'] / 60
    start_min = s['slot'] * bw
    center = start_min + s['n_minutes'] / 2
    s['tod_sin'] = np.sin(2 * np.pi * center / 1440)
    s['tod_cos'] = np.cos(2 * np.pi * center / 1440)
    s['bin_start'] = start_min.map(lambda x: f'{int(x // 60):02d}:00')

    # App information: SNS/video/webtoon/game minutes within the step + the longest-used app (excluding the home screen).
    a = am.copy()
    a['day'] = a['minute'].map(m.set_index('minute')['day'])
    a['mod'] = a['minute'].map(m.set_index('minute')['mod'])
    a = a.dropna(subset=['day'])
    a['slot'] = (a['mod'] // bw).astype(int)
    hed = a[a['category'].isin(HEDONIC_CATS)].groupby(['day', 'slot'])['sec'].sum() / 60
    s['hedonic_min'] = [hed.get((dd, sl), 0.0) for dd, sl in zip(s['day'], s['slot'])]
    per_app = (
        a[a['category'] != 'launcher']
        .groupby(['day', 'slot', 'app', 'category'], as_index=False)['sec']
        .sum()
    )
    top = (
        per_app.sort_values('sec', ascending=False)
        .drop_duplicates(['day', 'slot'])
        .set_index(['day', 'slot'])
    )
    keys = list(zip(s['day'], s['slot']))
    s['top_app'] = [top['app'].get(k, '(none)') for k in keys]
    s['top_app_min'] = [top['sec'].get(k, 0.0) / 60 for k in keys]
    s['top_app_category'] = [top['category'].get(k, 'none') for k in keys]
    home = a[a['category'] == 'launcher'].groupby(['day', 'slot'])['sec'].sum()
    only_home = [(t == '(none)') and (home.get(k, 0) > 0) for t, k in zip(s['top_app'], keys)]
    s.loc[only_home, 'top_app'] = '(home screen only)'
    s.loc[only_home, 'top_app_category'] = 'launcher'

    s = s.merge(inp_days, on='day', how='left')
    s['participant'] = pid
    s = s.sort_values(['day', 'slot']).reset_index(drop=True)
    s['step_in_day'] = s['slot'] + 1  # Step number within the day (1 .. ceil(24/h)).
    s['seq_index'] = np.arange(1, len(s) + 1)  # Position in the whole sequence (order fed to the model).
    cols = (
        [
            'participant',
            'date',
            'study_day',
            'step_in_day',
            'bin_start',
            't_intervention_day',
            'role',
            'seq_index',
        ]
        + STEP_FEATURES
        + ['top_app_category', 'top_app']
        + ['day_ok', 'collected_share', 'y_daily_total_min']
    )
    s = s[cols]
    num = s.select_dtypes('number').columns.difference(
        ['step_in_day', 'seq_index', 'study_day', 't_intervention_day']
    )
    s['y_daily_total_min'] = s['y_daily_total_min'].round(2)
    s[num] = s[num].round(4)
    return s


# Person-level variables
def build_person(pid, df, d, ss, int_start, src, h0):
    bd = d[d['t_intervention_day'] < 0]
    days = set(bd['day'])
    sh = pd.Timedelta(hours=h0)
    ssb = ss[(ss['start'] - sh).dt.normalize().isin(days)]
    p = {
        'participant': pid,
        'phase_source': src,
        'intervention_start': int_start.strftime('%Y-%m-%d'),
        'n_baseline_days': len(bd),
        'b_mean_daily_min': bd['screen_min'].mean(),
        'b_weekday_mean_min': bd.loc[bd['is_weekend'] == 0, 'screen_min'].mean(),
        'b_weekend_mean_min': bd.loc[bd['is_weekend'] == 1, 'screen_min'].mean(),
        'b_sd_daily_min': bd['screen_min'].std(),
        'hedonic_share': hedonic_share(df, ss, days, h0),
        'short_check_ratio': ssb['short_check'].mean() if len(ssb) else np.nan,
        'sessions_per_day': bd['n_sessions'].mean(),
    }
    out = pd.DataFrame([p])
    num = out.select_dtypes('number').columns
    out[num] = out[num].round(4)
    return out


# Excel output.
def readme(t_lo, t_hi):
    return pd.DataFrame(
        [
            (
                'Structure',
                f'Input = h-hour steps up to the origin -> predict one value: daily total usage {HORIZON} days after the origin (d+{HORIZON})',
            ),
            (
                'Main analysis',
                f'Origin = intervention day 6 (study day 21). Input days 1-21 -> predict daily total usage on study day {21 + HORIZON} (intervention day {6 + HORIZON}) (is_main_sample=1 in Y_target)',
            ),
            (
                'Auxiliary / extension',
                'Rows with other origins (rolling) are used to augment training samples or for horizon analyses',
            ),
            ('', ''),
            ('Sheets', ''),
            (
                'Input_{h}h',
                'h-hour timesteps (h=1-24), all dates. Rows per person = days x ceil(24/h). 8 model input features (blue) + app columns + reference columns. Do not feed rows after the origin',
            ),
            (
                'Y_target',
                f'Target y. 1 row = 1 origin. {ycol()} = daily total usage {HORIZON} days after the origin. Use only steps up to the origin as input',
            ),
            ('StepGuide / Daily / QC', 'Guide per resolution / daily summary / quality check'),
            ('', ''),
            ('y columns', ''),
            (
                'y_daily_total_min (input sheet)',
                'Daily total usage of the day the step belongs to. Reference only -- do not use as an input feature',
            ),
            (
                'Caution (leakage)',
                'A sample with origin d may use only steps with study_day <= d; the target is day d+HORIZON. Steps after the origin must never enter the input',
            ),
            ('', ''),
            (
                'role (reference)',
                f'input = preintervention + intervention days 0-6 / target = intervention days {t_lo}-{t_hi} / unused = afterwards. Used only for the original proposal setting',
            ),
            ('', ''),
            ('8 model input features (blue)', ''),
            ('usage_min', 'Screen-on time during the step (min)'),
            (
                'n_sessions / n_short_checks',
                'Number of screen sessions started in the step / of which shorter than 10 s',
            ),
            (
                'hedonic_min',
                'SNS, video, webtoon/web-novel/character-chat and game use during the step (min)',
            ),
            ('tod_sin, tod_cos', "Daily cyclic encoding of the step's center time (constant when h=24)"),
            ('is_weekend / is_intervention', 'Weekend indicator / intervention-period indicator'),
            ('', ''),
            ('App columns (reference / optional)', ''),
            (
                'top_app',
                'Name of the app used longest in the step (excluding the home screen). (none) if no use, (home screen only) if only the home screen was used',
            ),
            ('top_app_min', 'Minutes that app was used'),
            (
                'top_app_category',
                'Category of that app. Use this column instead of the app name when feeding a model (X_top_app_category in the npz)',
            ),
            (
                'Categories',
                'launcher, sns, video, content, game, music_audio, communication, browser_search, shopping_food, finance, transport_map, productivity_util, system, other',
            ),
            ('', ''),
            ('Reference columns', ''),
            (
                'max_session_min',
                'Longest session started in the step (min) -- can exceed the step length, so excluded from the input',
            ),
            (
                'n_intervention_prompts',
                'Number of intervention records (intervention_yn=1) -- delivered at fixed times, so excluded from the input',
            ),
            ('bin_hours', 'Step length (hours) -- always 1 for 1h'),
            ('', ''),
            ('Processing rules', ''),
            (
                'Step alignment',
                'Steps are aligned to day boundaries. e.g. h=5 -> 00-05,05-10,10-15,15-20,20-24',
            ),
            (
                'step_in_day',
                'Step number within the day; restarts at 1 every day (1-24 for h=1, 1-4 for h=6)',
            ),
            (
                'seq_index',
                'Position in the whole sequence (increasing from 1). For checking the model input order',
            ),
            (
                'Session attribution',
                'Usage time is split by minute and allocated to steps; session counts and longest session use the session start time',
            ),
            ('mask / day_ok', "1 if that day's collection rate is >= 90%"),
            (
                'Intervention start',
                'schedule CSV -> first day with intervention_yn = 1 -> assume first day + 14 days',
            ),
            (
                'npz',
                'X: [participants, days, steps per day, features], y: [participants, days], Y_dH: [participants, origin] (daily total usage HORIZON days after the origin), main_cutoff_day_index: position of the main-analysis origin (0-based)',
            ),
        ],
        columns=['Item', 'Description'],
    )


def to_id(df, num_id):
    out = df.drop(columns=['participant']).copy()
    out.insert(0, 'id', num_id)
    return out


def variables_sheet(id_map=None):
    V = [
        # Sheet, variable, group, model input, unit/value, description.
        (
            'Input_1h',
            'id',
            'Identifier',
            'X',
            '1, 2, 3 ...',
            'Participant number. Input_1h and Y_target are linked by id (number <-> file name in the table below)',
        ),
        ('Input_1h', 'date', 'Identifier', 'X', 'YYYY-MM-DD', 'Date (day boundary 00:00, Asia/Seoul)'),
        ('Input_1h', 'study_day', 'Identifier', 'X', '1-35', 'Study day (first day = 1)'),
        (
            'Input_1h',
            'step_in_day',
            'Identifier',
            'X',
            '1-24',
            'Hourly step number within the day (1 = 00:00-01:00)',
        ),
        ('Input_1h', 'bin_start', 'Identifier', 'X', 'HH:00', 'Step start time'),
        (
            'Input_1h',
            't_intervention_day',
            'Identifier',
            'X',
            'integer',
            'Days since intervention start (first intervention day = 0, negative before)',
        ),
        (
            'Input_1h',
            'role',
            'Identifier',
            'X',
            'input/target/unused',
            'Role in the original proposal setting: input = preintervention + intervention days 0-6, target = intervention days 7-13, unused = afterwards',
        ),
        (
            'Input_1h',
            'seq_index',
            'Identifier',
            'X',
            '1-',
            'Position in the whole sequence (model input order)',
        ),
        (
            'Input_1h',
            'usage_min',
            'Behavior',
            'O',
            'min (0-60)',
            'Screen-on time during the hour, including the home screen',
        ),
        (
            'Input_1h',
            'n_sessions',
            'Behavior',
            'O',
            'count',
            'Number of screen sessions started during the hour (screen turned on)',
        ),
        (
            'Input_1h',
            'n_short_checks',
            'Behavior',
            'O',
            'count',
            'Of these, sessions shorter than 10 s (habitual checking)',
        ),
        (
            'Input_1h',
            'hedonic_min',
            'App',
            'O',
            'min (0-60)',
            'Total use of SNS, video, webtoon/web-novel/character-chat and game apps',
        ),
        (
            'Input_1h',
            'tod_sin',
            'Time context',
            'O',
            '-1 to 1',
            'Sine encoding of the time of day (step center)',
        ),
        (
            'Input_1h',
            'tod_cos',
            'Time context',
            'O',
            '-1 to 1',
            'Cosine encoding of the time of day (23:00 and 00:00 are close)',
        ),
        ('Input_1h', 'is_weekend', 'Time context', 'O', '0/1', '1 on Saturday and Sunday'),
        ('Input_1h', 'is_intervention', 'Intervention', 'O', '0/1', '1 during the intervention period'),
        (
            'Input_1h',
            'top_app_category',
            'App',
            'optional',
            '14 categories + none',
            'Category of the app used longest during the hour (excluding the home screen). One-hot or embedding if used',
        ),
        (
            'Input_1h',
            'top_app',
            'App',
            'X',
            'app name',
            'Name of the app used longest during the hour. (none) = no use, (home screen only) = only the home screen. For interpretation',
        ),
        (
            'Input_1h',
            'day_ok',
            'Quality',
            'mask',
            '0/1',
            "1 if that day's collection rate is >= 90%. Days with 0 are excluded from loss and evaluation",
        ),
        (
            'Input_1h',
            'collected_share',
            'Quality',
            'X',
            '0-1',
            'Share of minutes in the step with collection records',
        ),
        (
            'Input_1h',
            'y_daily_total_min',
            'Target (reference)',
            'X',
            'min',
            'Daily total usage of the day the step belongs to. Same value for all steps of a day -- leakage if used as input',
        ),
        ('Y_target', 'id', 'Identifier', '-', '', 'Participant number (same as id in Input_1h)'),
        (
            'Y_target',
            'cutoff_date / cutoff_study_day',
            'Identifier',
            '-',
            '',
            'Forecast origin (today). Only steps up to this day are used as input',
        ),
        (
            'Y_target',
            'cutoff_t_intervention_day',
            'Identifier',
            '-',
            '',
            'Days since intervention start at the origin',
        ),
        (
            'Y_target',
            'target_date / target_study_day',
            'Identifier',
            '-',
            '',
            f'Target day = origin + {HORIZON} days (e.g. origin day 1 -> day {1 + HORIZON})',
        ),
        (
            'Y_target',
            'target_t_intervention_day',
            'Identifier',
            '-',
            '',
            'Days since intervention start on the target day',
        ),
        (
            'Y_target',
            ycol(),
            'Target',
            'y',
            'min',
            f'Daily total usage {HORIZON} days after the origin (the forecast target, 1 value)',
        ),
        (
            'Y_target',
            '(row range)',
            'Quality',
            '-',
            '',
            'Origins whose target day is outside the observed range or has < 90% collection are excluded from the sheet',
        ),
        (
            'Y_target',
            'is_main_sample',
            'Identifier',
            '-',
            '0/1',
            f'1 = main-analysis sample (origin = intervention day 6 (study day 21) -> target = study day {21 + HORIZON})',
        ),
    ]
    out = pd.DataFrame(V, columns=['Sheet', 'Variable', 'Group', 'Model input', 'Unit/value', 'Description'])
    note = pd.DataFrame(
        [
            ('', '', '', '', '', ''),
            (
                'Legend',
                'Model input',
                '',
                'O = input feature, optional = for comparison experiments, mask = for missing data, X = not an input, y = target',
                '',
                '',
            ),
            ('Legend', 'App categories', '', ', '.join(CATEGORIES), '', ''),
            ('Legend', 'Hedonic categories', '', ', '.join(sorted(HEDONIC_CATS)), '', ''),
        ],
        columns=out.columns,
    )
    if id_map:
        note = pd.concat(
            [
                note,
                pd.DataFrame(
                    [('', '', '', '', '', '')]
                    + [('id number', str(k), '', v, '', '') for k, v in id_map.items()],
                    columns=out.columns,
                ),
            ],
            ignore_index=True,
        )
    return pd.concat([out, note], ignore_index=True)


def write_excel(path, sheets):
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter

    with pd.ExcelWriter(path, engine='openpyxl') as xw:
        for n, df in sheets.items():
            df.to_excel(xw, sheet_name=n, index=False)
        hdr = PatternFill('solid', start_color='1F3864')
        fhdr = PatternFill('solid', start_color='2F5597')
        fcell = PatternFill('solid', start_color='DDEBF7')
        yhdr = PatternFill('solid', start_color='C55A11')
        ycell = PatternFill('solid', start_color='FCE4D6')
        for n, df in sheets.items():
            ws = xw.book[n]
            for row in ws.iter_rows(min_row=2):
                for c in row:
                    c.font = Font(name='Arial', size=10)
            for i, c in enumerate(ws[1], 1):
                col = df.columns[i - 1]
                c.font = Font(name='Arial', size=10, bold=True, color='FFFFFF')
                c.alignment = Alignment(vertical='center')
                c.fill = hdr
                paint = None
                if n.startswith('Input_') and col in STEP_FEATURES:
                    c.fill, paint = fhdr, fcell
                if (
                    (n == 'Y_daily' and col == 'y_daily_total_min')
                    or (n.startswith('Input_') and col.startswith('y_'))
                    or (n == 'Y_target' and col == ycol())
                ):
                    c.fill, paint = yhdr, ycell
                if paint:
                    for r in range(2, ws.max_row + 1):
                        ws.cell(r, i).fill = paint
                w = max(len(str(col)), df[col].head(100).map(lambda v: len(str(v))).max() if len(df) else 0)
                ws.column_dimensions[get_column_letter(i)].width = min(
                    w + 2, 110 if n in ('README', 'Variables') else 24
                )
            if n == 'Variables':
                for r in ws.iter_rows(min_row=2):
                    if r[3].value == 'O' or r[3].value == 'O (static)':
                        for c in r:
                            c.fill = fcell
                    elif r[2].value == 'Target':
                        for c in r:
                            c.fill = ycell
            if n == 'README':
                for r in ws.iter_rows(min_row=2):
                    if r[0].value in (
                        'Sheets',
                        'y columns',
                        '8 model input features (blue)',
                        'App columns (reference / optional)',
                        'Reference columns',
                        'Processing rules',
                        'Structure',
                        'role (reference)',
                    ):
                        r[0].font = Font(name='Arial', size=10, bold=True)
            elif n != 'QC':
                ws.freeze_panes = 'D2' if n.startswith('Input_') else 'B2'


# Run.
def process(path, out_dir, sched, baseline_days, h0, t_lo, t_hi, num_id=1):
    pid = Path(path).stem
    df = load(path, h0)
    ss, qc = build_sessions(df)
    m = minute_table(df, ss, h0)
    int_start, src = intervention_start(df, m, pid, sched, baseline_days, h0)
    d = build_daily(m, int_start, t_lo, t_hi)
    target = build_target(pid, d, int_start, t_lo, t_hi)
    next7 = build_next7(pid, target)
    main = next7[next7['is_main_sample'] == 1]
    person = build_person(pid, df, d, ss, int_start, src, h0)
    am = app_minutes(df, ss)
    steps = {h: build_steps(pid, m, d, h, am) for h in HOURS}
    other_apps = am.loc[am['category'] == 'other'].groupby('app')['sec'].sum().sort_values(ascending=False)

    n_in = int((d['role'] == 'input').sum())

    daily = d.drop(columns='day')
    daily = daily[
        [
            'date',
            'weekday',
            'study_day',
            't_intervention_day',
            'role',
            'is_intervention',
            'screen_min',
            'n_sessions',
            'n_short_checks',
            'n_intervention_prompts',
            'collected_share',
            'day_ok',
        ]
    ]
    daily[['screen_min', 'collected_share']] = daily[['screen_min', 'collected_share']].round(3)

    qc.update(
        {
            'participant': pid,
            'device_id': str(df['device_id'].iloc[0]),
            'period': f'{df["ts"].min():%Y-%m-%d %H:%M} ~ {df["ts"].max():%Y-%m-%d %H:%M}',
            'n_days_observed': len(d),
            'intervention_start': int_start.strftime('%Y-%m-%d'),
            'phase_source': src,
            'baseline_days': int((d['t_intervention_day'] < 0).sum()),
            'intervention_days_observed': int((d['t_intervention_day'] >= 0).sum()),
            'n_input_days (expected 21)': n_in,
            'n_days_with_y': int(target['mask'].sum()),
            'main_sample(origin=intervention day 6)': (
                f'input up to {main["cutoff_date"].iat[0]} -> predict {main["target_date"].iat[0]} (y={main[ycol()].iat[0]})'
                if len(main)
                else 'none'
            ),
            f'n_valid_samples(rolling, observed {HORIZON} days later)': int(next7['y_mask'].sum()),
            'unused_days(after target window)': int((d['role'] == 'unused').sum()),
            'total_screen_min_sessions': round(ss['dur_sec'].sum() / 60, 1),
            'total_screen_min_daily': round(d['screen_min'].sum(), 1),
            'usage_min_check(session total vs input-sheet total)': f'{ss["dur_sec"].sum() / 60:.1f} / {steps[HOURS[0]]["usage_min"].sum():.1f}',
            'days_low_collection(<90%)': int((d['day_ok'] == 0).sum()),
            'unclassified apps (other, minutes used)': ', '.join(
                f'{k}({v / 60:.0f})' for k, v in other_apps.items()
            )
            or '(none)',
            'proposal setting feasible (21 input days -> 7 late days)': 'yes'
            if n_in == 21 and int((d['role'] == 'target').sum()) == 7
            else 'no',
        }
    )
    # Participant identification: numeric id (1, 2, 3 ...) instead of the string ID.
    steps = {h: to_id(st, num_id) for h, st in steps.items()}
    next7 = to_id(next7[next7['y_mask'] == 1].drop(columns='y_mask'), num_id)  # Drop rows without a target.
    next7[['target_study_day', 'target_t_intervention_day']] = next7[
        ['target_study_day', 'target_t_intervention_day']
    ].astype(int)
    qc['id'] = num_id
    sheets = {
        'Variables': variables_sheet({num_id: pid}),
        **{f'Input_{h}h': steps[h] for h in HOURS},
        'Y_target': next7,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / (f'{pid}_{HOURS[0]}h.xlsx' if len(HOURS) == 1 else f'{pid}_multibin.xlsx')
    write_excel(out, sheets)
    return out, qc, steps, target, person, next7


def save_npz(out_dir, all_steps, all_targets, pids):
    """X: [participants, max days x steps per day, features], y: [participants, max days] (daily total usage); shorter series are NaN-padded"""
    D = max(len(t) for t in all_targets)
    y = np.full((len(pids), D), np.nan, dtype=np.float32)
    ym = np.zeros((len(pids), D), dtype=np.int8)
    role = np.full((len(pids), D), '', dtype=object)
    tday = np.full((len(pids), D), np.nan, dtype=np.float32)
    main_cut = np.full(len(pids), -1, dtype=np.int32)
    for i, t in enumerate(all_targets):
        mc = np.where(t['t_intervention_day'].values == INPUT_INT_DAYS - 1)[0]
        main_cut[i] = mc[0] if len(mc) else -1
        n = len(t)
        y[i, :n] = t['y_daily_total_min'].values
        ym[i, :n] = t['mask'].values
        role[i, :n] = t['role'].values
        tday[i, :n] = t['t_intervention_day'].values
    # Y7[i, d] = daily total usage HORIZON days after origin d.
    Y7 = np.full((len(pids), D), np.nan, dtype=np.float32)
    Y7[:, : D - HORIZON] = y[:, HORIZON:]
    for h in HOURS:
        spd = math.ceil(24 / h)
        L = D * spd
        X = np.full((len(pids), L, len(STEP_FEATURES)), np.nan, dtype=np.float32)
        xm = np.zeros((len(pids), L), dtype=np.int8)
        cats = ['none'] + CATEGORIES
        XC = np.full((len(pids), L), -1, dtype=np.int16)
        for i, st in enumerate(all_steps):
            s = st[h]
            n = min(len(s), L)
            X[i, :n] = s[STEP_FEATURES].values[:n]
            xm[i, :n] = s['day_ok'].values[:n]
            XC[i, :n] = s['top_app_category'].map({c: k for k, c in enumerate(cats)}).fillna(-1).values[:n]
        np.savez_compressed(
            out_dir / f'dataset_{h}h.npz',
            X=X.reshape(len(pids), D, spd, -1),
            X_mask=xm.reshape(len(pids), D, spd),
            y=y,
            y_mask=ym,
            X_top_app_category=XC.reshape(len(pids), D, spd),
            top_app_categories=np.array(cats),
            **{f'Y_d{HORIZON}': Y7},
            horizon=HORIZON,
            main_cutoff_day_index=main_cut,
            role=role.astype(str),
            t_intervention_day=tday,
            ids=np.arange(1, len(pids) + 1),
            participants=np.array(pids),
            features=np.array(STEP_FEATURES),
        )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('input')
    ap.add_argument('out_dir')
    ap.add_argument('--schedule')
    ap.add_argument('--baseline-days', type=int, default=14)
    ap.add_argument('--day-start-hour', type=int, default=0)
    ap.add_argument('--target-start', type=int, default=7)
    ap.add_argument('--target-end', type=int, default=13)
    ap.add_argument('--npz', action='store_true')
    ap.add_argument('--hours', default='1', help='Timestep (hours). e.g. 1 / 1,2,3,6 / all')
    ap.add_argument(
        '--horizon',
        type=int,
        default=3,
        help='Forecast horizon (days). origin d -> day d+horizon (default 3)',
    )
    a = ap.parse_args()
    global HOURS, HORIZON
    HORIZON = a.horizon
    HOURS = list(range(1, 25)) if a.hours == 'all' else [int(x) for x in a.hours.split(',')]
    sched = (
        pd.read_csv(a.schedule, dtype={'participant': str}).set_index('participant') if a.schedule else None
    )
    p = Path(a.input)
    files = sorted(p.glob('*.csv')) if p.is_dir() else [p]
    out_dir = Path(a.out_dir)
    S, T, P, N7, ids = [], [], [], [], []
    for k, f in enumerate(files, 1):
        out, qc, steps, tg, per, n7 = process(
            f, out_dir, sched, a.baseline_days, a.day_start_hour, a.target_start, a.target_end, num_id=k
        )
        S.append(steps)
        T.append(tg)
        P.append(per)
        N7.append(n7)
        ids.append(f.stem)
        print(f'[OK] {f.name} -> {out}')
        for k, v in qc.items():
            print(f'    {k}: {v}')
    if a.npz:
        save_npz(out_dir, S, T, ids)
        print(f'[OK] {len(HOURS)} npz file(s) -> {out_dir}')
    if len(files) > 1:
        write_excel(
            out_dir / 'ALL_participants.xlsx',
            {
                'Variables': variables_sheet({k: f.stem for k, f in enumerate(files, 1)}),
                **{f'Input_{h}h': pd.concat([s[h] for s in S], ignore_index=True) for h in HOURS},
                'Y_target': pd.concat(N7, ignore_index=True),
            },
        )
        print(f'[OK] merged -> {out_dir / "ALL_participants.xlsx"}')


if __name__ == '__main__':
    main()
