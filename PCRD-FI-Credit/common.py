"""Shared setup for the leveraged-loan defaults research notebooks.

Place this file next to the notebooks. Each notebook starts with:
    from common import *
That loads the shared monthly table M, LGD constants, and helpers.
"""
import os
import re
import glob
import warnings
import numpy as np
import pandas as pd
import statsmodels.api as sm
import matplotlib.pyplot as plt

warnings.filterwarnings('ignore')
pd.set_option('display.width', 160)
pd.set_option('display.max_columns', 30)

# ---- 1. Paths ----
DATA_DIR = '/Users/junhoson/Desktop/PCRD-FI/PCRD-FI-merge/Data/FED'
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(BASE_DIR, 'data')
os.makedirs(DATA, exist_ok=True)

# ---- 2. Print helper ----
def show(name, value):
    v = value if isinstance(value, (pd.Timestamp, str)) else round(float(value), 4)
    print(f'{name}: {v}')

# ---- 3. Fed FSR tables (May 2026) ----
def fsr(fig, cols):
    pat = re.compile(r'(?<![0-9])' + fig.replace('.', '_') + r'_')
    hits = [p for p in glob.glob(os.path.join(DATA_DIR, '**', '*.csv'), recursive=True)
            if pat.search(os.path.basename(p))]
    if len(hits) != 1:
        raise FileNotFoundError(f'Figure {fig}: expected one CSV in {DATA_DIR}, found {hits}')
    d = pd.read_csv(hits[0])
    d = d.loc[:, ~d.columns.astype(str).str.startswith('Unnamed')]
    d.columns = d.columns.str.strip()
    return d[cols]

dflt = fsr('2.9', ['Date', 'Realized default rate', 'Realized default rate including distressed exchanges'])
spr  = fsr('1.10', ['Date', 'B (monthly)', 'B (weekly)'])
ebp  = fsr('1.9', ['Date', 'Excess Bond Premium'])
icr  = fsr('2.6', ['Date', 'Median for all non-investment grade public firms'])

dflt.columns = ['month', 'headline', 'broad']
spr.columns  = ['date', 'b_monthly', 'b_weekly']
ebp.columns  = ['month', 'ebp']
icr.columns  = ['quarter', 'icr']

for d, c in [(dflt, 'month'), (spr, 'date'), (ebp, 'month')]:
    d[c] = pd.to_datetime(d[c])

q = icr.quarter.astype(str)
icr['quarter'] = (
    pd.PeriodIndex(q.str.replace(' ', ''), freq='Q').to_timestamp()
    if q.str.contains('Q').all()
    else pd.to_datetime(q).dt.to_period('Q').dt.to_timestamp()
)

# ---- 4. FRED series (cached locally in ./data) ----
def fred_series(sid):
    f = os.path.join(DATA, f'{sid}.csv')
    if not os.path.exists(f):
        pd.read_csv(f'https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}').to_csv(f, index=False)
    s = pd.read_csv(f, parse_dates=['observation_date'], index_col='observation_date')[sid]
    return pd.to_numeric(s, errors='coerce')

fred = {s: fred_series(s) for s in ['FEDFUNDS', 'UNRATE', 'DGS10', 'DBAA']}
ff = fred['FEDFUNDS']

# ---- 5. Published recovery benchmarks & base-case LGD choices ----
REF = {
    'rec_ex_2024': 0.71,
    'rec_ex_2023': 0.55,
    'redefault_2023': 0.46,
    'lme_redefault_or_ccc': 0.56,
    'sp_first_lien_rec_1987_2018': 0.687,
    'fitch_rec_2016_25': 0.62,
    'fitch_rec_2025': 0.43,
}
CHOICE = {'further_loss_second_default': 0.40, 'lgd_ordinary': 0.50, 'lgd_exchange': 0.35}
HIKE = pd.Timestamp('2022-03-16')
LGD_ORD, LGD_EX = CHOICE['lgd_ordinary'], CHOICE['lgd_exchange']

# ---- 6. Monthly master table M (Jan 1999 – Mar 2026) ----
months = pd.date_range('1999-01-01', '2026-03-01', freq='MS')
to_month = lambda s: s.dt.to_period('M').dt.to_timestamp()

spr['m'] = to_month(spr.date)
spread_all = spr.groupby('m').b_monthly.mean().fillna(spr.groupby('m').b_weekly.mean())
daily = pd.DataFrame({'dbaa': fred['DBAA'], 'dgs10': fred['DGS10']})
daily['m'] = to_month(daily.index.to_series())

M = pd.DataFrame(index=months)
M['spread']   = spread_all.reindex(months)
M['headline'] = dflt.set_index('month').headline.reindex(months)
M['broad']    = dflt.set_index('month').broad.reindex(months)
M['exch']     = M.broad - M.headline
M['ff']       = ff.reindex(months)
M['unrate']   = fred['UNRATE'].reindex(months)
M['baa']      = (daily.groupby('m').dbaa.mean() - daily.groupby('m').dgs10.mean()).reindex(months)
M['ebp']      = ebp.set_index('month').ebp.reindex(months)

y1719 = (M.index >= '2017-01-01') & (M.index <= '2019-12-01')
RATIO = M.loc[y1719, 'exch'].mean() / M.loc[y1719, 'headline'].mean()
M['exch_used'] = M.exch.where(M.broad.notna(), RATIO * M.headline)
M['EL']   = LGD_ORD * M.headline + LGD_EX * M.exch_used
M['C']    = M.spread - M.EL
M['C_hl'] = M.spread - LGD_ORD * M.headline

now = M.iloc[-1]
x_share = now.exch / now.broad
LGD_BLEND = LGD_ORD * (1 - x_share) + LGD_EX * x_share

# ---- 7. Statistical helpers ----
def pct_rank(series, today=None):
    s = series.dropna()
    today = s.iloc[-1] if today is None else today
    return (s < today).sum() / len(s)

def ols(y, X, lags=None, const=True):
    X = sm.add_constant(X) if const else X
    return sm.OLS(y, X, missing='drop').fit(
        **({'cov_type': 'HAC', 'cov_kwds': {'maxlags': lags}} if lags else {})
    )

def nw_var_of_mean(d, lags):
    u = np.asarray(d) - np.mean(d)
    T = len(u)
    S = sum((1.0 if l == 0 else 2 * (1 - l / (lags + 1))) * np.sum(u[l:] * u[:T - l])
            for l in range(lags + 1))
    return S / T**2

def dm_t(e_model, e_bench, lags=11, h=None):
    d = np.abs(e_model) - np.abs(e_bench)
    t = d.mean() / np.sqrt(nw_var_of_mean(d, lags))
    if h is not None:  # Harvey-Leybourne-Newbold (1997) small-sample correction, h = forecast horizon
        n = len(d)
        t = t * np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    return t

def ordinal(n):
    n = int(round(n))
    return f"{n}{'th' if 11 <= n % 100 <= 13 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"

print(f'common loaded: M {M.shape[0]} months {M.index[0]:%b %Y}-{M.index[-1]:%b %Y} | '
      f'loss-adjusted spread now {now.C:.2f} | ratio {RATIO:.4f}')

# ---- 8. Research chart defaults (pure Matplotlib rcParams) ----
from matplotlib import cycler

plt.rcParams.update({
    'figure.facecolor':   'white',
    'axes.facecolor':     'white',
    'axes.edgecolor':     '#4A4F55',
    'axes.linewidth':     0.7,
    'axes.spines.top':    False,
    'axes.spines.right':  False,
    'axes.grid':          True,
    'axes.grid.axis':     'y',
    'axes.axisbelow':     True,
    'grid.color':         '#E3E7EC',
    'grid.linewidth':     0.6,
    'axes.prop_cycle':    cycler(color=['#1B365D', '#7F9BB8', '#9E2A2B', '#52657A']),
    'font.family':        'sans-serif',
    'font.sans-serif':    ['Helvetica Neue', 'Arial', 'DejaVu Sans'],
    'font.size':          9.0,
    'axes.titlesize':     10.5,
    'axes.titleweight':   'semibold',
    'axes.titlecolor':    '#111827',
    'axes.labelsize':     9.0,
    'axes.labelcolor':    '#374151',
    'xtick.color':        '#4A4F55',
    'ytick.color':        '#4A4F55',
    'xtick.major.size':   3.0,
    'ytick.major.size':   0.0,
    'legend.frameon':     False,
    'legend.fontsize':    8.5,
    'figure.dpi':         120,
    'savefig.dpi':        300,
    'savefig.bbox':       'tight',
})