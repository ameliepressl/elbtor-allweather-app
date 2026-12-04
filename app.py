"""
Elbtor All-Weather Reserve - interactive backtest (Streamlit)
2270 Financial Modeling - Nova SBE - optional application

Run locally:  pip install -r requirements.txt  &&  streamlit run app.py
All calculations live in engine.py, which is copied from the group notebook (vFINAL).
"""
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

import engine as E

# ----------------------------------------------------------------------------------
GITHUB_URL = 'https://github.com/ameliepressl/elbtor-allweather-app'
NOTEBOOK_NAME = '2270_FM_Elbtor_AllWeather_vFINAL.ipynb'

# Figures printed in the final prospectus: (value, decimals shown, kind). The "Notebook check" tab recomputes
# them with the notebook's settings and compares. If the group changes the prospectus, update here.
PROSPECTUS = {
    'Section 4 – ten-year track record (Nov 2016 – Oct 2026)': {
        ('Strategy', 'Annualized average return'): (2.61, 2, 'pct'),    # attribution total, p. 7
        ('Strategy', 'CAGR'): (2.57, 2, 'pct'),                         # p. 7
        ('Strategy', 'Return above cash (CAGR difference)'): (1.7, 1, 'pct'),
        ('Strategy', 'Volatility'): (3.6, 1, 'pct'),
        ('Strategy', 'Sharpe ratio'): (0.47, 2, 'num'),
        ('Strategy', 'Maximum drawdown'): (9.0, 1, 'pct'),
        ('Strategy', 'Alpha (p.a.)'): (0.62, 2, 'pct'),
        ('Strategy', 'Alpha t-stat'): (0.77, 2, 'num'),
        ('Strategy', 'Beta'): (0.4, 1, 'num'),
        ('Strategy', 'Information ratio'): (0.24, 2, 'num'),           # "appraisal ratio"
        ('Strategy', 'Alternative IR (active return / tracking error)'): (-0.21, 2, 'num'),
        ('Strategy', 'Tracking error'): (4.4, 1, 'pct'),
        ('Strategy', 'Beta vs MSCI World (EUR)'): (0.11, 2, 'num'),
        ('Benchmark', 'CAGR'): (3.4, 1, 'pct'),
        ('Benchmark', 'Return above cash (CAGR difference)'): (2.5, 1, 'pct'),
        ('Benchmark', 'Volatility'): (6.1, 1, 'pct'),
        ('Benchmark', 'Sharpe ratio'): (0.43, 2, 'num'),
        ('Benchmark', 'Maximum drawdown'): (17.6, 1, 'pct'),
        ('Cash', 'CAGR'): (0.9, 1, 'pct'),
        ('Cash', 'Volatility'): (0.1, 1, 'pct'),
    },
    'Section 5 – 3-year holding periods in the ten-year window': {
        ('Strategy', 'Number of periods'): (1783, 0, 'num'),
        ('Strategy', 'Share of periods with a gain'): (79, 0, 'pct'),
        ('Strategy', 'Share of periods beating cash'): (77, 0, 'pct'),
        ('Strategy', 'Share of periods ahead of the 30/70'): (50, 0, 'pct'),
        ('Strategy', 'Worst'): (-2.0, 1, 'pct'),
        ('Benchmark', 'Share of periods with a gain'): (69, 0, 'pct'),
        ('Benchmark', 'Share of periods beating cash'): (63, 0, 'pct'),
    },
    'Sections 1 and 5 – full period since Feb 2014': {
        ('Strategy', 'Sharpe ratio'): (0.59, 2, 'num'),
        ('Benchmark', 'Sharpe ratio'): (0.62, 2, 'num'),
    },
    'Sections 3, 6 and 7 – allocation, tail risk, costs (ten-year window)': {
        ('Equities', 'Average capital share'): (12.8, 1, 'pct'),
        ('Bunds', 'Average capital share'): (74.4, 1, 'pct'),
        ('Gold', 'Average capital share'): (12.9, 1, 'pct'),
        ('Equities', 'Average risk share'): (25.5, 1, 'pct'),
        ('Bunds', 'Average risk share'): (36.7, 1, 'pct'),
        ('Gold', 'Average risk share'): (37.7, 1, 'pct'),
        ('Strategy', '99% daily VaR'): (-0.64, 2, 'pct'),
        ('Benchmark', '99% daily VaR'): (-1.02, 2, 'pct'),
        ('Strategy', '99% daily expected shortfall'): (-0.81, 2, 'pct'),
        ('Benchmark', '99% daily expected shortfall'): (-1.52, 2, 'pct'),
        ('Strategy', 'Annual turnover (x NAV)'): (0.73, 2, 'num'),
        ('Strategy', 'Trading costs incl. first purchase (p.a.)'): (0.04, 2, 'pct'),
        ('Equities', 'Return attribution (p.a.)'): (1.52, 2, 'pct'),
        ('Gold', 'Return attribution (p.a.)'): (1.54, 2, 'pct'),
        ('Bunds', 'Return attribution (p.a.)'): (-0.41, 2, 'pct'),
    },
}
# ----------------------------------------------------------------------------------

# house colours of the v7 notebook; cash slightly darker than in the notebook so it stays
# distinguishable from the 30/70 on screen (it is also dashed)
C_STRAT, C_BENCH, C_CASH, C_BASE = '#1B2A41', '#9AAEC4', '#6E685C', '#C0612B'
C_ASSET = {'equity': '#1B2A41', 'bonds': '#B7C4D1', 'gold': '#A8873A', 'bond_short': '#8FA7BF'}
CASH_NAME = 'Cash (ECB deposit rate)'
BASE_NAME = 'Base case (prospectus)'
SNAPSHOT_DIR = Path(__file__).parent / 'data'

st.set_page_config(page_title='Elbtor All-Weather Reserve · Backtest', page_icon='⚓', layout='wide')


# ---------------------------------------------------------------- data ------------
def _save_snapshot(close, divs, rf):
    try:
        SNAPSHOT_DIR.mkdir(exist_ok=True)
        close.to_csv(SNAPSHOT_DIR / 'close.csv')
        divs.to_csv(SNAPSHOT_DIR / 'divs.csv')
        rf.to_frame('rf').to_csv(SNAPSHOT_DIR / 'rf.csv')
    except Exception:
        pass        # read-only file system: the app still works with live data


def _load_snapshot():
    rd = lambda f: pd.read_csv(SNAPSHOT_DIR / f, index_col=0, parse_dates=True)
    return rd('close.csv'), rd('divs.csv'), rd('rf.csv')['rf']


@st.cache_data(ttl=24 * 3600, show_spinner='Downloading prices from Yahoo Finance and the ECB rate from FRED …')
def get_data():
    """Live API download (as in the notebook); falls back to the last saved snapshot if the API fails."""
    try:
        close, divs, rf = E.download_raw()
        _save_snapshot(close, divs, rf)
        source = 'live'
    except Exception as err:
        if not (SNAPSHOT_DIR / 'close.csv').exists():
            raise RuntimeError(f'Data download failed and no snapshot is available: {err}') from err
        close, divs, rf = _load_snapshot()
        source = 'snapshot'
    rets, rf_ann, rf_daily, info = E.build_returns(close, divs, rf)
    info['source'] = source
    return rets, rf_ann, rf_daily, info


def _kw(items):
    kw = dict(items)
    if 'assets' in kw:
        kw['assets'] = list(kw['assets'])
    if 'hold_fee' in kw:
        kw['hold_fee'] = dict(kw['hold_fee'])
    return kw


def _bench(eq):
    return {'equity': eq, 'bond_broad': 1 - eq}


@st.cache_data(show_spinner=False)
def run(kw_items, bench_eq, eval_start, eval_end, fee):
    rets, rf_ann, rf_daily, _ = get_data()
    return E.evaluate(rets, rf_ann, rf_daily, _kw(kw_items), _bench(bench_eq), eval_start, eval_end, fee)


@st.cache_data(show_spinner=False)
def run_full(kw_items, bench_eq, eval_end, fee):
    """Full available period since Feb 2014 (notebook: FULL_INCEPTION) up to eval_end."""
    rets, rf_ann, rf_daily, _ = get_data()
    return E.evaluate(rets, rf_ann, rf_daily, _kw(kw_items), _bench(bench_eq), None, eval_end, fee)


@st.cache_data(show_spinner=False)
def run_periods(kw_items, bench_eq, eval_end, fee):
    rets, rf_ann, rf_daily, _ = get_data()
    return E.period_table(rets, rf_ann, rf_daily, _kw(kw_items), _bench(bench_eq), eval_end, fee)


def _compare(values, reference):
    rows = []
    for (col, row), (ref, dec, kind) in reference.items():
        val = values[(col, row)] * (100 if kind == 'pct' else 1)
        tol = 0.5 * 10 ** (-dec) + 1e-9                  # half a unit of the last printed digit
        diff = val - ref
        status = '✓' if abs(diff) <= tol else ('≈' if abs(diff) <= 4 * tol else '✗')
        unit = '%' if kind == 'pct' else ''
        rows.append({'Portfolio': col, 'Measure': row, 'Prospectus': f'{ref:,.{dec}f}{unit}',
                     'App (recomputed)': f'{val:,.{dec + 2}f}{unit}', 'Match': status})
    return pd.DataFrame(rows)


@st.cache_data(show_spinner='Checking the app against the notebook …')
def notebook_check():
    """Notebook settings and windows; every figure in PROSPECTUS recomputed and compared, plus the
    notebook's look-ahead tests (1a: information set of the weights, 1b: NAV)."""
    rets, rf_ann, rf_daily, _ = get_data()
    head = E.evaluate(rets, rf_ann, rf_daily, inception=E.headline_inception(rets))   # notebook Table 2
    full = E.evaluate(rets, rf_ann, rf_daily)                                          # FULL_INCEPTION
    v = {}
    for col in ['Strategy', 'Benchmark', 'Cash']:
        for row, x in head['table'][col].items():
            v[(col, row)] = x
    roll, hold = E.holding_table({'Strategy': head['r_s'], 'Benchmark': head['r_b'], 'Cash': head['r_c']})
    for col in hold.index:
        for row, x in hold.loc[col].items():
            v[(col, row)] = x
    v[('Strategy', 'Number of periods')] = len(roll)
    v[('Strategy', 'Share of periods ahead of the 30/70')] = (roll['Strategy'] > roll['Benchmark']).mean()
    v[('Strategy', 'Sharpe ratio full')] = full['table'].loc['Sharpe ratio', 'Strategy']
    st_ = head['strat']
    reb = E.rebalance_flags(rets.index, E.REBAL_FREQ).reindex(st_.index).values
    names = {'equity': 'Equities', 'bonds': 'Bunds', 'gold': 'Gold'}
    years = len(head['r_s']) / 252
    for a, nm in names.items():
        v[(nm, 'Average capital share')] = st_['w_' + a].mean()
        v[(nm, 'Average risk share')] = st_.loc[reb, 'rc_' + a].mean()
        v[(nm, 'Return attribution (p.a.)')] = st_['contrib_' + a].sum() / years
    for lab, r in [('Strategy', head['r_s']), ('Benchmark', head['r_b'])]:
        var = r.quantile(0.01)
        v[(lab, '99% daily VaR')] = var
        v[(lab, '99% daily expected shortfall')] = r[r <= var].mean()
    v[('Strategy', 'Annual turnover (x NAV)')] = head['impl']['Annual turnover (x NAV)']
    v[('Strategy', 'Trading costs incl. first purchase (p.a.)')] = st_['cost'].sum() / years
    tables = {}
    for group, ref in PROSPECTUS.items():
        vv = dict(v)
        if group.startswith('Sections 1 and 5'):
            vv = {('Strategy', 'Sharpe ratio'): full['table'].loc['Sharpe ratio', 'Strategy'],
                  ('Benchmark', 'Sharpe ratio'): full['table'].loc['Sharpe ratio', 'Benchmark']}
        tables[group] = _compare(vv, ref)
    passed_1a, d = E.information_set_test(rets)
    passed_1b, cut = E.lookahead_test(rets, rf_ann, head['inception'])
    return tables, passed_1a and passed_1b, d, cut, head['r_s'].index[0], head['r_s'].index[-1], len(head['r_s'])


try:
    rets, rf_ann, rf_daily, info = get_data()
except Exception as err:
    st.error(f'Could not load the data. {err}')
    st.stop()

# ---------------------------------------------------------------- sidebar ---------
full_first = (E.inception_date(rets) + pd.offsets.MonthBegin(1)).date()      # Feb 2014
headline_first = pd.Timestamp(E.HEADLINE_START).date()                       # Nov 2016
last_day = rets.index[-1].date()
EXEC_OPTIONS = {
    'base': ('Closing auction, signal from previous close (base)', {'signal_lag': 1}),
    'same': ('Same-close signal (idealised, not executable)', {'signal_lag': 0}),
    'old': ('Signal two days before the trade', {'signal_lag': 2}),
    'delay': ('Order one trading day after month-end', {'signal_lag': 1, 'trade_delay': 1}),
}
BASE = dict(window=E.VOL_WINDOW, freq=E.REBAL_FREQ, tc=E.TC_BPS, execution='base', gold=True,
            bond='bonds', custody=False, fee=0.0, use_target=False, target=5.0, max_gross=150, spread=10, floor=False,
            bench_eq=30, period=(headline_first, last_day))
for k, v in BASE.items():
    st.session_state.setdefault(k, v)


def reset():
    for k, v in BASE.items():
        st.session_state[k] = v


with st.sidebar:
    st.markdown('### ⚓ Your assumptions')
    st.caption('Change one or more assumptions. Every chart and table updates and is compared with the '
               'prospectus base case, the 30/70 portfolio and cash.')
    st.button('Reset to prospectus base case', on_click=reset, width='stretch')

    st.markdown('**Allocation rule**')
    st.slider('Volatility window (trading days)', 20, 252, key='window', step=5,
              help='Look-back used to estimate each asset\'s volatility. Base case: 60 days (≈ 3 months).')
    st.select_slider('Rebalancing frequency', options=['D', 'W', 'M'], key='freq',
                     format_func={'D': 'Daily', 'W': 'Weekly', 'M': 'Monthly'}.get,
                     help='Holdings drift between rebalancing dates. Base case: monthly.')
    st.radio('Trade execution', list(EXEC_OPTIONS), key='execution', format_func=lambda k: EXEC_OPTIONS[k][0],
             help='Base case: on the last trading day of the month the order goes into the Xetra closing auction, '
                  'with weights estimated from returns up to the previous close, so the order can be prepared in '
                  'advance. The other options are the robustness variants of the notebook (Section 8).')

    st.markdown('**Holdings**')
    st.checkbox('Include Xetra-Gold', key='gold', help='Without gold the portfolio holds only equities and Bunds.')
    st.radio('Bund sleeve', ['bonds', 'bond_short'], key='bond',
             format_func={'bonds': '2.5–5.5y (EXHC)', 'bond_short': '1.5–2.5y (EXHB)'}.get)

    st.markdown('**Costs**')
    st.slider('Transaction cost (bp per € traded)', 0, 100, key='tc',
              help='Base case: 5 bp per euro traded, including the first purchase, for the strategy and the 30/70. '
                   'Costs reduce the invested capital.')
    st.checkbox('Pass on the Xetra-Gold custody fee (0.30% p.a.)', key='custody',
                help='Charged separately by the custodian (0.025% per month), not through the price; not deducted '
                     'in the base case. Deducted daily from the gold holding, as in the notebook (Section 8).')
    st.slider('Management fee (% p.a.)', 0.0, 1.0, key='fee', step=0.05,
              help=f'Not part of the reported backtest (base case 0). The prospectus illustrates '
                   f'{E.MGMT_FEE_ILLUSTRATIVE:.2%}. Deducted daily from the strategy, as in the notebook.')

    with st.expander('Leverage: volatility target'):
        st.checkbox('Scale the portfolio to a volatility target', key='use_target')
        st.slider('Target volatility (% p.a.)', 2.0, 10.0, key='target', step=0.5,
                  disabled=not st.session_state.use_target)
        st.slider('Maximum gross exposure (%)', 100, 300, key='max_gross', step=10,
                  disabled=not st.session_state.use_target)
        st.slider('Funding spread over the ECB rate (bp)', 0, 100, key='spread', step=5,
                  disabled=not st.session_state.use_target)
        st.checkbox('Floor the borrowing rate at 0% (cash loan)', key='floor',
                    disabled=not st.session_state.use_target)

    st.markdown('**Benchmark**')
    st.slider('30/70 benchmark: equity share (%)', 0, 100, key='bench_eq', step=5,
              help='Rest in iShares Core € Govt Bond (EUNH). Base case: 30/70. Cash is always shown as well.')

    st.markdown('**Evaluation period**')
    st.slider('Months shown', min_value=full_first, max_value=last_day, key='period', format='MMM YYYY',
              help='Prospectus headline: the last ten years, Nov 2016 – Oct 2026. Data allow a start in Feb 2014.')

    st.divider()
    src = 'live API data' if info['source'] == 'live' else '⚠️ saved snapshot (API unavailable)'
    st.caption(f"Data: Yahoo Finance (yfinance) and FRED {E.RF_SERIES}, {src}; "
               f"{info['first']:%d %b %Y} – {info['last']:%d %b %Y}, daily.  \n"
               f"[Source code on GitHub]({GITHUB_URL})")

S = st.session_state
assets = ['equity', S.bond] + (['gold'] if S.gold else [])
kw = {'assets': tuple(assets), 'window': S.window, 'freq': S.freq, 'tc_bps': S.tc, **EXEC_OPTIONS[S.execution][1]}
if S.custody and S.gold:
    kw['hold_fee'] = (('gold', E.GOLD_CUSTODY_PA),)
if S.use_target:
    kw.update(target_vol=S.target / 100, max_gross=S.max_gross / 100, spread=S.spread / 1e4,
              floor_borrow=S.floor)
eval_start, eval_end = (pd.Timestamp(d) for d in S.period)
if (eval_end - eval_start).days < 365:
    st.warning('Please choose an evaluation period of at least one year.')
    st.stop()

KW = tuple(sorted(kw.items()))
BASE_KW = tuple(sorted({'assets': tuple(E.STRATEGY_ASSETS)}.items()))
fee = S.fee / 100
res = run(KW, S.bench_eq / 100, eval_start, eval_end, fee)
base = run(BASE_KW, 0.30, eval_start, eval_end, 0.0)
is_base = (kw == {'assets': tuple(E.STRATEGY_ASSETS), 'window': E.VOL_WINDOW, 'freq': E.REBAL_FREQ,
                  'tc_bps': E.TC_BPS, 'signal_lag': E.SIGNAL_LAG}) and S.bench_eq == 30 and fee == 0
is_headline = is_base and tuple(S.period) == BASE['period']
T, Tb = res['table'], base['table']
r_s, r_b, r_c = res['r_s'], res['r_b'], res['r_c']
bench_name = f'{S.bench_eq}/{100 - S.bench_eq} portfolio'

chk_tables, chk_la, chk_d, chk_cut, chk_first, chk_last, chk_n = notebook_check()
chk_all = pd.concat(list(chk_tables.values()))
n_ok, n_all = (chk_all['Match'] == '✓').sum(), len(chk_all)

# ---------------------------------------------------------------- header ----------
st.markdown("<span style='letter-spacing:.2em;font-size:.8rem;color:#5D7A99'>ELBTOR ASSET MANAGEMENT · HAMBURG</span>",
            unsafe_allow_html=True)
st.title('All-Weather Reserve')
st.markdown('*Investing the Hanseatic way.* A risk-parity reserve of global equities, German Bunds and physical gold '
            'for money that would otherwise sit in deposits but will not be needed for at least three years: the '
            'strategic reserves of Mittelstand companies, entrepreneurial families and foundations. '
            '**Change the assumptions on the left** to see how the result compares with cash and with a 30/70 portfolio.')
if is_headline:
    st.info(f'You are looking at the **prospectus base case** over the ten-year headline window. The app reproduces '
            f'**{n_ok} of {n_all}** prospectus figures (see the *Notebook check* tab).', icon='📘')
elif is_base:
    st.info('Base-case settings over a different period than the prospectus headline (Nov 2016 – Oct 2026).', icon='📘')
else:
    st.caption('Grey figures in brackets show the prospectus base case over the same period.')


def tile(col, label, v, bench_v, pct, higher_better, base_v=None, delta_text=None):
    val = f'{v:.2%}' if pct else f'{v:.2f}'
    if delta_text is None:
        # difference of the DISPLAYED (rounded) values, so a tile never contradicts what it shows
        diff = round(v * 100, 2) - round(bench_v * 100, 2) if pct else round(v, 2) - round(bench_v, 2)
        delta_text = f'{diff:+.2f} pp vs 30/70' if pct else f'{diff:+.2f} vs 30/70'
        col.metric(label, val, delta_text, delta_color='normal' if higher_better else 'inverse')
    else:
        col.metric(label, val, delta_text, delta_color='off')
    if base_v is not None and not is_base:
        col.caption(f'base case ({base_v:.2%})' if pct else f'base case ({base_v:.2f})')


k = st.columns(5)
tile(k[0], 'Return p.a. (CAGR)', T.loc['CAGR', 'Strategy'], T.loc['CAGR', 'Benchmark'], True, True,
     Tb.loc['CAGR', 'Strategy'])
above = T.loc['Return above cash (CAGR difference)', 'Strategy']
tile(k[1], 'Above cash p.a.', above, None, True, True, Tb.loc['Return above cash (CAGR difference)', 'Strategy'],
     delta_text=f"cash {T.loc['CAGR', 'Cash']:.2%} p.a.")
tile(k[2], 'Volatility p.a.', T.loc['Volatility', 'Strategy'], T.loc['Volatility', 'Benchmark'], True, False,
     Tb.loc['Volatility', 'Strategy'])
tile(k[3], 'Sharpe ratio', T.loc['Sharpe ratio', 'Strategy'], T.loc['Sharpe ratio', 'Benchmark'], False, True,
     Tb.loc['Sharpe ratio', 'Strategy'])
tile(k[4], 'Max drawdown', T.loc['Maximum drawdown', 'Strategy'], T.loc['Maximum drawdown', 'Benchmark'], True,
     False, Tb.loc['Maximum drawdown', 'Strategy'])


# ---------------------------------------------------------------- figure 1 --------
def cum_series(r, start):
    return pd.concat([pd.Series(1.0, index=[start]), (1 + r).cumprod()])


inc = res['inception']
cum_s, cum_b, cum_c = cum_series(r_s, inc), cum_series(r_b, inc), cum_series(r_c, inc)
fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.75, 0.25], vertical_spacing=0.04)
fig.add_trace(go.Scatter(x=cum_s.index, y=cum_s, name='All-Weather Reserve (net of costs)',
                         line=dict(color=C_STRAT, width=2.2), hovertemplate='%{y:.3f}'), 1, 1)
fig.add_trace(go.Scatter(x=cum_b.index, y=cum_b, name=bench_name,
                         line=dict(color=C_BENCH, width=2), hovertemplate='%{y:.3f}'), 1, 1)
fig.add_trace(go.Scatter(x=cum_c.index, y=cum_c, name=CASH_NAME,
                         line=dict(color=C_CASH, width=2, dash='dash'), hovertemplate='%{y:.3f}'), 1, 1)
if not is_base:
    cum_base = cum_series(base['r_s'], base['inception'])
    fig.add_trace(go.Scatter(x=cum_base.index, y=cum_base, name=BASE_NAME,
                             line=dict(color=C_BASE, width=1.6, dash='dot'), hovertemplate='%{y:.3f}'), 1, 1)
rel = (cum_s / cum_b - 1) * 100
fig.add_trace(go.Scatter(x=rel.index, y=rel, name='Strategy relative to 30/70 (%)', fill='tozeroy',
                         line=dict(color=C_STRAT, width=1), fillcolor='rgba(27,42,65,0.35)',
                         hovertemplate='%{y:.1f}%', showlegend=False), 2, 1)
fig.add_hline(y=1, line=dict(color='#BBBBBB', width=1), row=1, col=1)
fig.update_yaxes(title_text='Value of €1', row=1, col=1)
fig.update_yaxes(title_text='vs 30/70 (%)', row=2, col=1)
fig.update_layout(height=560, hovermode='x unified', margin=dict(l=10, r=10, t=95, b=10),
                  legend=dict(orientation='h', y=1.02, yanchor='bottom', x=0), template='plotly_white',
                  title=dict(text=f'Cumulative performance: €1 invested at the close of {inc:%d %b %Y} (all start at 1)',
                             font_size=15, y=0.98, yanchor='top'))
st.plotly_chart(fig, width='stretch')
st.caption(f"€1 grew to **€{cum_s.iloc[-1]:.2f}** with the strategy, **€{cum_b.iloc[-1]:.2f}** with the 30/70 "
           f"and **€{cum_c.iloc[-1]:.2f}** in cash ({r_s.index[0]:%b %Y} – {r_s.index[-1]:%b %Y}, {len(r_s)} trading "
           f"days). Deepest fall from a peak: strategy {T.loc['Maximum drawdown', 'Strategy']:.1%}, 30/70 "
           f"{T.loc['Maximum drawdown', 'Benchmark']:.1%}, cash {T.loc['Maximum drawdown', 'Cash']:.1%} (cash lost only "
           f"through negative interest rates). The 30/70 remains the reference for alpha and beta.")

# ---------------------------------------------------------------- tabs ------------
(tab_perf, tab_hold, tab_per, tab_alloc, tab_risk, tab_years, tab_impl, tab_check, tab_method) = st.tabs(
    ['Performance table', '3-year holding periods', 'Periods & regimes', 'Allocation', 'Risk', 'Calendar years',
     'Costs & attribution', '✓ Notebook check', 'Methodology'])

with tab_perf:
    show = pd.DataFrame({'Your strategy': T['Strategy'], bench_name: T['Benchmark'], CASH_NAME: T['Cash']})
    if not is_base:
        show[BASE_NAME] = Tb['Strategy']
    fmt = pd.DataFrame({c: [E.fmt_value(i, v) for i, v in show[c].items()] for c in show.columns}, index=show.index)
    c1, c2 = st.columns([1.3, 1])
    c1.dataframe(fmt, width='stretch', height=525)
    sr, sb = T.loc['Sharpe ratio', 'Strategy'], T.loc['Sharpe ratio', 'Benchmark']
    dd, ddb = T.loc['Maximum drawdown', 'Strategy'], T.loc['Maximum drawdown', 'Benchmark']
    beta, t_a = T.loc['Beta', 'Strategy'], T.loc['Alpha t-stat', 'Strategy']
    vol = T.loc['Volatility', 'Strategy']
    c2.markdown('**What the numbers mean for a strategic reserve**')
    c2.markdown(
        f"- **Above cash.** {above:+.2%} a year more than deposits at the ECB rate "
        f"(30/70: {T.loc['Return above cash (CAGR difference)', 'Benchmark']:+.2%}).\n"
        f"- **Risk.** Volatility {vol:.1%} vs {T.loc['Volatility', 'Benchmark']:.1%}; indicative risk class "
        f"**{E.indicative_risk_class(vol)} of 7** (30/70: {E.indicative_risk_class(T.loc['Volatility', 'Benchmark'])}).\n"
        f"- **Losses.** The deepest fall from a peak was {dd:.1%} vs {ddb:.1%}. Unlike a deposit, the reserve can "
        f"lose money for a while; that is why it is meant for three years or more.\n"
        f"- **Risk-adjusted.** Sharpe ratio {sr:.2f} vs {sb:.2f}: per unit of risk the strategy earned "
        f"{'more' if sr > sb + 0.05 else 'less' if sr < sb - 0.05 else 'about the same'} than the 30/70.\n"
        f"- **Beta {beta:.2f}.** When the 30/70 moves by 1%, the strategy tends to move by {beta:.1f}%.\n"
        f"- **Alpha {T.loc['Alpha (p.a.)', 'Strategy']:.2%} p.a., t = {t_a:.2f}.** "
        + ('Statistically significant at 5% (|t| > 1.96).' if abs(t_a) > 1.96 else
           'Not statistically significant (|t| < 1.96): a different risk profile, not proven skill.') + "\n"
        f"- **Appraisal ratio {T.loc['Information ratio', 'Strategy']:.2f}** (information ratio = alpha / residual risk). "
        f"As active return over tracking error it is {T.loc['Alternative IR (active return / tracking error)', 'Strategy']:.2f}.")
    c2.caption('Daily total returns, 252 days p.a. Average return = mean × 252; volatility = st. dev. × √252; '
               'Sharpe on excess returns over the ECB deposit rate (undefined for cash); alpha and beta from regressing '
               'daily excess returns on the 30/70\'s; alpha annualized, beta not. Strategy and 30/70 net of ETF fees and '
               'the same trading costs, including the first purchase; before management and custody fees unless set on '
               'the left. Maximum drawdown counts the starting value as a possible peak.')
    st.download_button('Download daily returns (CSV)',
                       pd.DataFrame({'strategy': r_s, 'portfolio_30_70': r_b, 'cash': r_c}).to_csv(),
                       'allweather_daily_returns.csv', 'text/csv')

# full period since Feb 2014 (notebook: r_s_full, r_b_full, rf_full) with the user's assumptions
full = run_full(KW, S.bench_eq / 100, eval_end, fee)
full_base = run_full(BASE_KW, 0.30, eval_end, 0.0)

with tab_hold:
    st.markdown('**The client\'s question: what if I hold for three years?** Every possible holding period in the '
                'selected window (prospectus: the ten-year window; notebook Figure 5 and Table 2c), with your assumptions.')
    hy = st.select_slider('Holding period (years)', options=[1, 2, 3, 4, 5], value=E.HOLDING_YEARS, key='hold_years')
    series = {'Strategy': r_s, 'Benchmark': r_b, 'Cash': r_c}
    if not is_base:
        series[BASE_NAME] = base['r_s']
    if len(r_s) <= hy * 252 + 20:
        st.info('The selected window is too short for this holding period.')
    else:
        roll, htab = E.holding_table(series, hy)
        names = {'Strategy': 'Strategy', 'Benchmark': bench_name, 'Cash': CASH_NAME, BASE_NAME: BASE_NAME}
        style = {'Strategy': (C_STRAT, 'solid', 2), 'Benchmark': (C_BENCH, 'solid', 2), 'Cash': (C_CASH, 'dash', 2),
                 BASE_NAME: (C_BASE, 'dot', 1.6)}
        fh = go.Figure()
        for kname in series:
            color, dash, width = style[kname]
            fh.add_trace(go.Scatter(x=roll.index, y=roll[kname] * 100, name=names[kname],
                                    line=dict(color=color, dash=dash, width=width), hovertemplate='%{y:.2f}%'))
        fh.add_hline(y=0, line=dict(color='#888888', width=1))
        fh.update_layout(height=430, hovermode='x unified', template='plotly_white', yaxis_title='% p.a.',
                         legend=dict(orientation='h', y=1.02, yanchor='bottom', x=0), margin=dict(l=10, r=10, t=85, b=10),
                         title=dict(text=f'Annualized return over every {hy}-year holding period (shown at the end date)',
                                    y=0.98, yanchor='top'))
        st.plotly_chart(fh, width='stretch')
        c1, c2 = st.columns([1.3, 1])
        ht = htab.rename(index=names).copy()
        for ccol in ['Worst', 'Median', 'Best']:
            ht[ccol] = ht[ccol].map('{:.2%}'.format)
        for ccol in ['Share of periods with a gain', 'Share of periods beating cash']:
            ht[ccol] = ht[ccol].map(lambda x: '–' if pd.isna(x) else f'{x:.0%}')
        c1.dataframe(ht, width='stretch')
        beat_b = (roll['Strategy'] > roll['Benchmark']).mean()
        c2.markdown(
            f"Entering on any day in the window and holding for {hy} year{'s' if hy > 1 else ''} made money in "
            f"**{htab.loc['Strategy', 'Share of periods with a gain']:.0%}** of cases and beat cash in "
            f"**{htab.loc['Strategy', 'Share of periods beating cash']:.0%}** "
            f"(30/70: {htab.loc['Benchmark', 'Share of periods with a gain']:.0%} and "
            f"{htab.loc['Benchmark', 'Share of periods beating cash']:.0%}). The worst {hy}-year result was "
            f"{htab.loc['Strategy', 'Worst']:.1%} a year. The strategy was ahead of the 30/70 in {beat_b:.0%} of the periods.")
        c2.caption(f'{len(roll):,} overlapping periods of {int(hy * 252)} trading days; they overlap, so the window holds only '
                   f'{len(r_s) // int(hy * 252)} separate blocks. Same formulas as the notebook.')

with tab_per:
    st.markdown('**Standard periods** (notebook Table 2b): the last 3, 5 and 10 years and the full period, all ending '
                f'at {eval_end:%b %Y}, with your assumptions. Short windows depend heavily on the market phase.')
    ptab = run_periods(KW, S.bench_eq / 100, eval_end, fee).copy()
    ptab = ptab.rename(index={'Benchmark': bench_name, 'Cash': CASH_NAME}, level=1)
    for ccol in ['CAGR', 'Volatility', 'Max drawdown']:
        ptab[ccol] = ptab[ccol].map('{:.2%}'.format)
    ptab['Sharpe'] = ptab['Sharpe'].map(lambda x: '–' if pd.isna(x) else f'{x:.2f}')
    ptab.index = ptab.index.set_names(['Period', 'Portfolio'])
    st.dataframe(ptab, width='stretch', height=36 * (len(ptab) + 1) + 3)

    st.markdown('**Market regimes** (notebook Table 4): performance while the ECB deposit rate was negative, in the '
                '2022 inflation shock and since 2023, cut from the full period since February 2014, with your assumptions.')
    rseries = {'Strategy': full['r_s']}
    if not is_base:
        rseries[BASE_NAME] = full_base['r_s']
    rseries[bench_name] = full['r_b']
    rseries[CASH_NAME] = full['r_c']
    if 'gold' in assets:
        nog = run_full(tuple(sorted({**kw, 'assets': tuple(a for a in assets if a != 'gold')}.items())),
                       S.bench_eq / 100, eval_end, fee)
        rseries_tab = {**rseries, 'Without gold': nog['r_s']}
    else:
        rseries_tab = rseries
    reg = E.regime_stats(rseries, rf_daily, rf_ann)
    reg_tab = E.regime_stats(rseries_tab, rf_daily, rf_ann)
    colors = {'Strategy': C_STRAT, BASE_NAME: C_BASE, bench_name: C_BENCH, CASH_NAME: C_CASH}
    fr = make_subplots(rows=1, cols=2, subplot_titles=('CAGR (% p.a.)', 'Sharpe ratio'), horizontal_spacing=0.08)
    regimes_present = list(dict.fromkeys(reg.index.get_level_values(0)))
    short = {kk: kk.split(' (')[0] + '<br>' + kk.split(' (')[1].rstrip(')') for kk in regimes_present}
    for lab in rseries:
        sub = reg.xs(lab, level=1).reindex(regimes_present)
        for j, (m, scale) in enumerate([('CAGR', 100), ('Sharpe', 1)], start=1):
            if m == 'Sharpe' and lab == CASH_NAME:
                continue
            fr.add_trace(go.Bar(x=[short[kk] for kk in regimes_present], y=sub[m] * scale, name=lab,
                                marker_color=colors[lab], marker_line=dict(color='white', width=2),
                                showlegend=(j == 1), legendgroup=lab,
                                hovertemplate=lab + ': %{y:.2f}<extra></extra>'), 1, j)
    fr.update_layout(barmode='group', height=460, template='plotly_white',
                     legend=dict(orientation='h', y=-0.2, yanchor='top', x=0), margin=dict(l=10, r=10, t=40, b=40))
    st.plotly_chart(fr, width='stretch')
    rt = reg_tab.copy()
    rt['CAGR'] = rt['CAGR'].map('{:.2%}'.format)
    rt['Cumulative return'] = rt['Cumulative return'].map('{:.2%}'.format)
    rt['Volatility'] = rt['Volatility'].map('{:.2%}'.format)
    rt['Sharpe'] = rt['Sharpe'].map(lambda x: '–' if pd.isna(x) else f'{x:.2f}')
    rt['Days'] = rt['Days'].astype(int)
    rt.index = rt.index.set_names(['Regime', 'Portfolio'])
    st.dataframe(rt, width='stretch')
    st.caption('CAGR is annualized within each regime; for the single year 2022 read the cumulative return.')
    sh = reg['Sharpe'].unstack()
    wins = [kk.split(' (')[0] for kk in regimes_present if sh.loc[kk, 'Strategy'] > sh.loc[kk, bench_name]]
    st.markdown(f"The strategy had a higher Sharpe ratio than the 30/70 in **{len(wins)} of {len(regimes_present)}** "
                f"regimes" + (f": {', '.join(wins)}." if wins else '.')
                + ' A setting that only wins in one regime, such as the gold rally since 2023, is fragile.')
    full_tbl = pd.DataFrame({'Strategy': full['table']['Strategy'], bench_name: full['table']['Benchmark']})
    st.caption(f"Full period since {full['r_s'].index[0]:%b %Y}: Sharpe ratio {full_tbl.loc['Sharpe ratio', 'Strategy']:.2f} "
               f"vs {full_tbl.loc['Sharpe ratio', bench_name]:.2f} for the 30/70.")

with tab_alloc:
    strat = res['strat']
    reb = E.rebalance_flags(rets.index, S.freq).reindex(strat.index).values
    c1, c2 = st.columns([2.2, 1])
    fa = go.Figure()
    for a in assets:
        fa.add_trace(go.Scatter(x=strat.index, y=strat['w_' + a] * 100, name=E.LABELS[a], stackgroup='w',
                                line=dict(width=0.5, color=C_ASSET[a]), hovertemplate='%{y:.1f}%'))
    fa.update_layout(height=400, hovermode='x unified', template='plotly_white', yaxis_title='% of NAV',
                     title='Capital weights over time', legend=dict(orientation='h', y=-0.15),
                     margin=dict(l=10, r=10, t=40, b=10))
    c1.plotly_chart(fa, width='stretch')
    avg = pd.DataFrame({'Capital': [strat['w_' + a].mean() for a in assets],
                        'Risk (ex ante)': [strat.loc[reb, 'rc_' + a].mean() for a in assets]},
                       index=[E.LABELS[a] for a in assets])
    fb = go.Figure()
    for a, name in zip(assets, avg.index):
        fb.add_trace(go.Bar(x=avg.columns, y=avg.loc[name] * 100, name=name, marker_color=C_ASSET[a],
                            marker_line=dict(color='white', width=2),
                            text=[f'{v:.0%}' for v in avg.loc[name]], textposition='inside',
                            insidetextfont=dict(color='white' if a in ('equity', 'gold') else '#1B2A41'),
                            hovertemplate=name + ': %{y:.1f}%<extra></extra>'))
    fb.update_layout(barmode='stack', height=400, template='plotly_white', showlegend=False,
                     title='Average capital vs risk share', yaxis_title='%', margin=dict(l=10, r=10, t=40, b=10))
    c2.plotly_chart(fb, width='stretch')
    if S.use_target:
        st.caption(f"Average gross exposure {res['impl']['Average gross exposure']:.0%}; "
                   f"at the leverage cap on {strat['at_cap'].mean():.0%} of days.")

with tab_risk:
    f = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08,
                      subplot_titles=('Realised 3-month volatility (% p.a.)', 'Drawdown from previous peak (%)'))
    for r, name, color, dash in [(r_s, 'Strategy', C_STRAT, 'solid'), (r_b, bench_name, C_BENCH, 'solid'),
                                 (r_c, CASH_NAME, C_CASH, 'dash')]:
        if name != CASH_NAME:
            f.add_trace(go.Scatter(x=r.index, y=r.rolling(63).std() * np.sqrt(252) * 100, name=name, legendgroup=name,
                                   line=dict(color=color, width=2, dash=dash), hovertemplate='%{y:.2f}%'), 1, 1)
        f.add_trace(go.Scatter(x=r.index, y=E.drawdown(r) * 100, name=name, legendgroup=name,
                               showlegend=(name == CASH_NAME), line=dict(color=color, width=2, dash=dash),
                               hovertemplate='%{y:.2f}%'), 2, 1)
    f.update_layout(height=560, hovermode='x unified', template='plotly_white',
                    legend=dict(orientation='h', y=1.1), margin=dict(l=10, r=10, t=60, b=10))
    st.plotly_chart(f, width='stretch')
    c1, c2 = st.columns(2)
    rows = {}
    for q in [0.05, 0.01]:
        for name, r in [('Strategy', r_s), (bench_name, r_b)]:
            var = r.quantile(q)
            rows.setdefault(f'{1 - q:.0%} daily VaR', {})[name] = f'{var:.2%}'
            rows.setdefault(f'{1 - q:.0%} daily expected shortfall', {})[name] = f'{r[r <= var].mean():.2%}'
    c1.markdown('**Daily tail risk (historical)**')
    c1.dataframe(pd.DataFrame(rows).T, width='stretch')
    rc_rows = {}
    for lab, r in [('Strategy', r_s), (bench_name, r_b), (CASH_NAME, r_c), ('MSCI World (EUR)', rets['equity'].loc[r_s.index])]:
        v = r.std() * np.sqrt(252)
        rc_rows[lab] = {'Volatility': f'{v:.2%}', 'Risk class (1-7)': E.indicative_risk_class(v)}
    c2.markdown('**Indicative risk class**')
    c2.dataframe(pd.DataFrame(rc_rows).T, width='stretch')
    c2.caption('PRIIPs volatility bands (below 0.5% = 1, 0.5–5% = 2, 5–12% = 3, 12–20% = 4, 20–30% = 5, 30–80% = 6, '
               'above 80% = 7) applied to annualized volatility; indicative only, as in notebook cell c025.')

with tab_years:
    yearly = pd.DataFrame({'Strategy': (1 + r_s).groupby(r_s.index.year).prod() - 1,
                           bench_name: (1 + r_b).groupby(r_b.index.year).prod() - 1,
                           CASH_NAME: (1 + r_c).groupby(r_c.index.year).prod() - 1})
    fy = go.Figure()
    for name, color in [('Strategy', C_STRAT), (bench_name, C_BENCH), (CASH_NAME, C_CASH)]:
        fy.add_trace(go.Bar(x=yearly.index.astype(str), y=yearly[name] * 100, name=name, marker_color=color,
                            marker_line=dict(color='white', width=2),
                            hovertemplate=name + ' %{x}: %{y:.2f}%<extra></extra>'))
    fy.update_layout(barmode='group', height=420, template='plotly_white', yaxis_title='%',
                     title='Calendar-year returns (first and last year may be partial)',
                     legend=dict(orientation='h', y=1.1), margin=dict(l=10, r=10, t=60, b=10))
    st.plotly_chart(fy, width='stretch')
    st.dataframe((yearly * 100).round(2).T, width='stretch')

with tab_impl:
    strat = res['strat']
    years = len(r_s) / 252
    attrib = pd.Series({E.LABELS[a]: strat['contrib_' + a].sum() / years for a in assets})
    attrib['Cash / funding'] = strat['contrib_cash'].sum() / years
    attrib['Transaction costs'] = -strat['cost'].sum() / years
    if fee:
        attrib['Management fee'] = -fee * len(r_s) / 252 / years
    attrib['Total'] = attrib.sum()
    c1, c2 = st.columns(2)
    c1.markdown('**Return attribution (% p.a., sum of daily contributions)**')
    c1.dataframe((attrib * 100).round(2).rename('% p.a.'), width='stretch')
    c2.markdown('**Implementation**')
    impl = res['impl']
    c2.dataframe(pd.Series({'Annual turnover (× NAV)': f"{impl['Annual turnover (x NAV)']:.2f}",
                            'Trading-cost drag (p.a.)': f"{impl['Transaction cost drag (p.a.)']:.3%}",
                            'Management fee (p.a.)': f'{fee:.2%}',
                            'Average gross exposure': f"{impl['Average gross exposure']:.0%}",
                            'Average cash weight': f"{impl['Average cash weight']:.1%}"}, name='value'),
                 width='stretch')
    c2.caption('Turnover and cost drag exclude the initial purchase. ETF fees are reflected in ETF prices.')

with tab_check:
    st.markdown(f"**Is the app consistent with the notebook?** Independently of the settings on the left, the app "
                f"recomputes the notebook's base case with the functions copied from `{NOTEBOOK_NAME}` (ten-year window "
                f"{chk_first:%d %b %Y} – {chk_last:%d %b %Y}, {chk_n} trading days, and the full period since Feb 2014) "
                f"and compares every figure the final prospectus prints.")
    c1, c2, c3 = st.columns(3)
    c1.metric('Figures matching the prospectus', f'{n_ok} / {n_all}')
    c2.metric('Look-ahead tests (notebook 1a, 1b)', 'passed' if chk_la else 'FAILED')
    c3.metric('Data used', 'live API' if info['source'] == 'live' else 'saved snapshot')

    def _style(col):
        return ['color: #1E7B34; font-weight: 600' if v == '✓' else
                'color: #B7791F; font-weight: 600' if v == '≈' else 'color: #B42318; font-weight: 600' for v in col]
    for group, tbl in chk_tables.items():
        st.markdown(f'**{group}**')
        st.dataframe(tbl.style.apply(_style, subset=['Match']), width='stretch', hide_index=True,
                     height=36 * (len(tbl) + 1) + 3)
    st.caption(f"✓ = equal to the prospectus at the printed precision (difference at most half a unit of the last digit); "
               f"≈ = within a few units of that digit, typically because Yahoo Finance revised historical prices or "
               f"distributions after the notebook was run; ✗ = different. Look-ahead tests: (1a) changing all returns from "
               f"{chk_d:%d %b %Y} onwards leaves the weights traded on that day unchanged; (1b) changing all returns after "
               f"{chk_cut:%d %b %Y} leaves the strategy's value up to that date unchanged.")

with tab_method:
    st.markdown(f"""
**Same calculations as the notebook.** `engine.py` contains `target_weights`, `rebalance_flags`, `backtest`,
`run_strategy` and `perf_stats` copied unchanged from `{NOTEBOOK_NAME}`, together with its data cleaning,
total-return construction, inception rule, holding-period, period and regime calculations. With the default settings
the app reproduces the prospectus (see *Notebook check*).

**Data.** Daily Xetra closing prices and distributions from Yahoo Finance (yfinance); total returns built as
r = (Pₜ + Dₜ)/Pₜ₋₁ − 1. Risk-free rate and cash benchmark: ECB deposit facility rate (FRED {E.RF_SERIES}), ACT/360.
Download {E.START_DATE} to {E.END_DATE}; the first year is a warm-up for the volatility estimates, so the earliest
start is February 2014. Rows with a missing quote are dropped ({info['dropped_rows']} rows). Cached for 24 hours.

**Windows.** The prospectus headline is the last ten years (€1 invested at the close of 31 Oct 2016). The full
period since February 2014 is shown alongside: it includes 2014–2016, which were strong for balanced portfolios.
Holding periods use the selected window (prospectus: ten years); market regimes are cut from the full period, as in the notebook.

**Allocation rule.** At each rebalancing close, weight wᵢ = (1/σᵢ) / Σⱼ(1/σⱼ), with σ estimated from daily returns
over the chosen window. Holdings drift between rebalancing dates. Long-only and fully invested, unless a volatility
target is switched on: the portfolio is then scaled to the target, capped at the maximum gross exposure, and
borrowing costs the ECB rate plus the funding spread.

**Timing (only information available at the time).** On the last trading day of each month the order goes into
the Xetra closing auction; the weights use returns **up to the previous close** (signal lag 1), so the order can be
prepared before the auction, and the new weights earn returns from the next day. The other execution options are the
notebook's robustness variants: a same-close signal (idealised, not executable), a signal two days old, and an order
one trading day after month-end (the 30/70 then trades on the same calendar).

**Costs.** 5 bp per euro traded for the strategy and the 30/70, including the first purchase, whose cost is part of
the first return. Costs reduce the invested capital, so the portfolio never holds more than 100%. The Xetra-Gold custody
fee (0.025% a month) and management fees are not deducted in the base case; both can be switched on.

**Benchmarks.** (1) Cash at the ECB deposit rate, a policy-rate proxy for the return on overnight cash (bank deposit
rates differed). (2) 30/70: equity share in iShares Core MSCI World (EUNL), the rest in iShares Core € Govt Bond (EUNH),
rebalanced monthly, net of the same trading costs; the reference for alpha and beta.

**Limitations.** A backtest over one sample with one severe stress episode (2022). Choosing the best settings after
looking at the results would be overfitting: the app shows sensitivity, it does not pick parameters.

Fictional asset manager created for a university assignment. Not investment advice. [Source code]({GITHUB_URL})
""")
