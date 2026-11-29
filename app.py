"""
Hanseatic All-Weather Strategy - interactive backtest (Streamlit)
2270 Financial Modeling - Nova SBE - optional application

Run locally:  pip install -r requirements.txt  &&  streamlit run app.py
All calculations live in engine.py, which is copied from the group notebook.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

import engine as E

# ----------------------------------------------------------------------------------
# Links to fill in before submission (shown in the sidebar and the Methodology tab)
GITHUB_URL = 'https://github.com/ameliepressl/elbtor-allweather-app'
NOTEBOOK_NAME = '2270_FM_Elbtor_AllWeather_v5.ipynb'
# ----------------------------------------------------------------------------------

C_STRAT, C_BENCH = '#0B2545', '#8DA9C4'
C_BASE = '#7A7A7A'
C_ASSET = {'equity': '#C0392B', 'bonds': '#5D7A99', 'gold': '#C9A227', 'bond_short': '#8FA7BF'}
SNAPSHOT_DIR = Path(__file__).parent / 'data'

st.set_page_config(page_title='Hanseatic All-Weather · Backtest', page_icon='⚓', layout='wide')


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


@st.cache_data(show_spinner=False)
def run(strategy_kw_items, bench_equity, eval_start, eval_end):
    rets, rf_ann, rf_daily, _ = get_data()
    kw = dict(strategy_kw_items)
    if 'assets' in kw:
        kw['assets'] = list(kw['assets'])
    bench_w = {'equity': bench_equity, 'bond_broad': 1 - bench_equity}
    return E.evaluate(rets, rf_ann, rf_daily, kw, bench_w, eval_start, eval_end)


try:
    rets, rf_ann, rf_daily, info = get_data()
except Exception as err:
    st.error(f'Could not load the data. {err}')
    st.stop()

# ---------------------------------------------------------------- sidebar ---------
BASE = dict(window=E.VOL_WINDOW, freq=E.REBAL_FREQ, tc=E.TC_BPS, lag=E.EXEC_LAG, gold=True,
            bond='bonds', use_target=False, target=5.0, max_gross=150, spread=10, floor=False,
            bench_eq=30)
first_month = (E.inception_date(rets) + pd.offsets.MonthBegin(1)).date()
last_day = rets.index[-1].date()
BASE['period'] = (first_month, last_day)

for k, v in BASE.items():
    st.session_state.setdefault(k, v)


def reset():
    for k, v in BASE.items():
        st.session_state[k] = v


with st.sidebar:
    st.markdown('### ⚓ Your assumptions')
    st.caption('Change one or more assumptions. Every chart and table updates and is compared with '
               'the base case of the prospectus and with the benchmark.')
    st.button('Reset to prospectus base case', on_click=reset, width='stretch')

    st.markdown('**Allocation rule**')
    st.slider('Volatility window (trading days)', 20, 252, key='window', step=5,
              help='Look-back used to estimate each asset\'s volatility. Base case: 60 days (≈ 3 months).')
    st.select_slider('Rebalancing frequency', options=['D', 'W', 'M'], key='freq',
                     format_func={'D': 'Daily', 'W': 'Weekly', 'M': 'Monthly'}.get,
                     help='Holdings drift between rebalancing dates. Base case: monthly.')
    st.radio('Execution', [1, 2], key='lag', horizontal=True,
             format_func={1: 'Same close (lag 1)', 2: 'Next day (lag 2)'}.get)

    st.markdown('**Holdings**')
    st.checkbox('Include Xetra-Gold', key='gold',
                help='Without gold the portfolio holds only equities and Bunds.')
    st.radio('Bund sleeve', ['bonds', 'bond_short'], key='bond',
             format_func={'bonds': '2.5–5.5y (EXHC)', 'bond_short': '1.5–2.5y (EXHB)'}.get)

    st.markdown('**Costs**')
    st.slider('Transaction cost (bp per € traded)', 0, 100, key='tc',
              help='Base case: 5 bp. Costs are deducted from cash at each rebalancing.')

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
    st.slider('Benchmark equity share (%)', 0, 100, key='bench_eq', step=5,
              help='Rest in iShares Core € Govt Bond (EUNH). Base case: 30/70.')

    st.markdown('**Evaluation period**')
    st.slider('Months shown', min_value=first_month, max_value=last_day, key='period', format='MMM YYYY')

    st.divider()
    src = 'live API data' if info['source'] == 'live' else '⚠️ saved snapshot (API unavailable)'
    st.caption(f"Data: Yahoo Finance (yfinance) and FRED {E.RF_SERIES}, {src}; "
               f"{info['first']:%d %b %Y} – {info['last']:%d %b %Y}, daily.  \n"
               f"[Source code on GitHub]({GITHUB_URL})")

S = st.session_state
assets = ['equity', S.bond] + (['gold'] if S.gold else [])
kw = {'assets': tuple(assets), 'window': S.window, 'freq': S.freq, 'tc_bps': S.tc, 'lag': S.lag}
if S.use_target:
    kw.update(target_vol=S.target / 100, max_gross=S.max_gross / 100, spread=S.spread / 1e4,
              floor_borrow=S.floor)
eval_start, eval_end = (pd.Timestamp(d) for d in S.period)
if (eval_end - eval_start).days < 365:
    st.warning('Please choose an evaluation period of at least one year.')
    st.stop()

res = run(tuple(sorted(kw.items())), S.bench_eq / 100, eval_start, eval_end)
base = run(tuple(sorted({'assets': tuple(E.STRATEGY_ASSETS)}.items())), 0.30, eval_start, eval_end)
is_base = (kw == {'assets': tuple(E.STRATEGY_ASSETS), 'window': E.VOL_WINDOW, 'freq': E.REBAL_FREQ,
                  'tc_bps': E.TC_BPS, 'lag': E.EXEC_LAG}) and S.bench_eq == 30
T, Tb = res['table'], base['table']
r_s, r_b = res['r_s'], res['r_b']

# ---------------------------------------------------------------- header ----------
st.markdown(f"<span style='letter-spacing:.2em;font-size:.8rem;color:#5D7A99'>ELBTOR ASSET MANAGEMENT · HAMBURG</span>",
            unsafe_allow_html=True)
st.title('Hanseatic All-Weather Strategy')
st.markdown('Inverse-volatility (risk-parity) portfolio of global equities, German Bunds and physical gold, '
            'for conservative German foundations. **Change the assumptions on the left** to see how the '
            'result and the comparison with the benchmark respond.')
if is_base:
    st.info('You are looking at the **prospectus base case**. The numbers match Table 2 of the prospectus '
            'when the full period is selected.', icon='📘')
else:
    st.caption('Grey figures in brackets show the prospectus base case over the same period.')

bench_name = f'Benchmark {S.bench_eq}/{100 - S.bench_eq}'
k = st.columns(5)
tiles = [('CAGR', 'Return p.a. (CAGR)', True), ('Volatility', 'Volatility p.a.', False),
         ('Sharpe ratio', 'Sharpe ratio', True), ('Maximum drawdown', 'Max drawdown', False),
         ('Alpha (p.a.)', 'Alpha p.a.', True)]
for col, (row, label, higher_better) in zip(k, tiles):
    v, b = T.loc[row, 'Strategy'], T.loc[row, 'Benchmark']
    pct = row in E.PCT_ROWS
    val = f'{v:.2%}' if pct else f'{v:.2f}'
    if row == 'Alpha (p.a.)':
        delta = f"t = {T.loc['Alpha t-stat', 'Strategy']:.2f}"
        col.metric(label, val, delta, delta_color='off')
    else:
        diff = v - b
        delta = (f'{diff * 100:+.2f} pp vs benchmark' if pct else f'{diff:+.2f} vs benchmark')
        col.metric(label, val, delta, delta_color='normal' if higher_better else 'inverse')
    if not is_base:
        bv = Tb.loc[row, 'Strategy']
        col.caption(f"base case ({bv:.2%})" if pct else f"base case ({bv:.2f})")


# ---------------------------------------------------------------- figure 1 --------
def cum_series(r, start):
    c = (1 + r).cumprod()
    return pd.concat([pd.Series(1.0, index=[start]), c])


inc = res['inception']
cum_s, cum_b = cum_series(r_s, inc), cum_series(r_b, inc)
cum_base = cum_series(base['r_s'], base['inception'])

fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.75, 0.25], vertical_spacing=0.04)
if not is_base:
    fig.add_trace(go.Scatter(x=cum_base.index, y=cum_base, name='Base case (prospectus)',
                             line=dict(color=C_BASE, width=1.5, dash='dot'),
                             hovertemplate='%{y:.3f}'), 1, 1)
fig.add_trace(go.Scatter(x=cum_s.index, y=cum_s, name='Strategy (net of costs)',
                         line=dict(color=C_STRAT, width=2), hovertemplate='%{y:.3f}'), 1, 1)
fig.add_trace(go.Scatter(x=cum_b.index, y=cum_b, name=bench_name,
                         line=dict(color=C_BENCH, width=2), hovertemplate='%{y:.3f}'), 1, 1)
rel = (cum_s / cum_b - 1) * 100
fig.add_trace(go.Scatter(x=rel.index, y=rel, name='Strategy relative to benchmark (%)', fill='tozeroy',
                         line=dict(color=C_STRAT, width=1), fillcolor='rgba(11,37,69,0.35)',
                         hovertemplate='%{y:.1f}%', showlegend=False), 2, 1)
fig.add_hline(y=1, line=dict(color='#BBBBBB', width=1), row=1, col=1)
fig.update_yaxes(title_text='Value of €1', row=1, col=1)
fig.update_yaxes(title_text='Relative (%)', row=2, col=1)
fig.update_layout(height=560, hovermode='x unified', margin=dict(l=10, r=10, t=95, b=10),
                  legend=dict(orientation='h', y=1.02, yanchor='bottom', x=0), template='plotly_white',
                  title=dict(text=f'Cumulative performance, both start at 1 on {inc:%d %b %Y}', font_size=15,
                             y=0.98, yanchor='top'))
st.plotly_chart(fig, width='stretch')
st.caption(f"€1 grew to **€{cum_s.iloc[-1]:.2f}** with the strategy and **€{cum_b.iloc[-1]:.2f}** "
           f"with the benchmark ({r_s.index[0]:%b %Y} – {r_s.index[-1]:%b %Y}, {len(r_s)} trading days).")

# ---------------------------------------------------------------- tabs ------------
tab_perf, tab_alloc, tab_risk, tab_years, tab_impl, tab_method = st.tabs(
    ['Performance table', 'Allocation', 'Risk', 'Calendar years', 'Costs & attribution', 'Methodology'])

with tab_perf:
    show = pd.DataFrame({'Your strategy': T['Strategy'], bench_name: T['Benchmark']})
    if not is_base:
        show['Base case (prospectus)'] = Tb['Strategy']
    fmt = pd.DataFrame({c: [E.fmt_value(i, v) for i, v in show[c].items()] for c in show.columns},
                       index=show.index)
    c1, c2 = st.columns([1.2, 1])
    c1.dataframe(fmt, width='stretch', height=490)
    sr, sb = T.loc['Sharpe ratio', 'Strategy'], T.loc['Sharpe ratio', 'Benchmark']
    dd, ddb = T.loc['Maximum drawdown', 'Strategy'], T.loc['Maximum drawdown', 'Benchmark']
    beta, t_a = T.loc['Beta', 'Strategy'], T.loc['Alpha t-stat', 'Strategy']
    c2.markdown('**What the numbers mean for a foundation**')
    c2.markdown(
        f"- **Risk-adjusted return.** Sharpe ratio {sr:.2f} vs {sb:.2f} for the benchmark: per unit of risk the "
        f"strategy earned {'more' if sr > sb + 0.05 else 'less' if sr < sb - 0.05 else 'about the same'}.\n"
        f"- **Losses.** The deepest fall from a peak was {dd:.1%} vs {ddb:.1%}. For a foundation this is "
        f"the decisive number, since large drawdowns force spending cuts.\n"
        f"- **Beta {beta:.2f}.** When the benchmark moves by 1%, the strategy tends to move by {beta:.1f}%.\n"
        f"- **Alpha {T.loc['Alpha (p.a.)', 'Strategy']:.2%} p.a., t = {t_a:.2f}.** "
        + ('Statistically significant at 5% (|t| > 1.96).' if abs(t_a) > 1.96 else
           'Not statistically significant (|t| < 1.96): no evidence of skill.') + "\n"
        f"- **Information ratio {T.loc['Information ratio', 'Strategy']:.2f}.** Alpha per unit of "
        f"strategy-specific (residual) risk.")
    c2.caption('Daily total returns, 252 days p.a. Average return = mean × 252; volatility = st. dev. × √252; '
               'Sharpe on excess returns over the ECB deposit rate; alpha and beta from regressing daily excess '
               'returns on the benchmark\'s; alpha annualized, beta not. Strategy net of costs, benchmark gross.')
    st.download_button('Download daily returns (CSV)',
                       pd.DataFrame({'strategy': r_s, 'benchmark': r_b, 'rf': res['rf_s']}).to_csv(),
                       'allweather_daily_returns.csv', 'text/csv')

with tab_alloc:
    strat = res['strat']
    lab = {**E.LABELS}
    reb = E.rebalance_flags(rets.index, S.freq).reindex(strat.index).values
    c1, c2 = st.columns([2.2, 1])
    fa = go.Figure()
    for a in assets:
        fa.add_trace(go.Scatter(x=strat.index, y=strat['w_' + a] * 100, name=lab[a], stackgroup='w',
                                line=dict(width=0.5, color=C_ASSET[a]), hovertemplate='%{y:.1f}%'))
    fa.update_layout(height=400, hovermode='x unified', template='plotly_white', yaxis_title='% of NAV',
                     title='Capital weights over time', legend=dict(orientation='h', y=-0.15),
                     margin=dict(l=10, r=10, t=40, b=10))
    c1.plotly_chart(fa, width='stretch')
    avg = pd.DataFrame({'Capital': [strat['w_' + a].mean() for a in assets],
                        'Risk (ex ante)': [strat.loc[reb, 'rc_' + a].mean() for a in assets]},
                       index=[lab[a] for a in assets])
    fb = go.Figure()
    for a, name in zip(assets, avg.index):
        fb.add_trace(go.Bar(x=avg.columns, y=avg.loc[name] * 100, name=name, marker_color=C_ASSET[a],
                            marker_line=dict(color='white', width=2),
                            text=[f'{v:.0%}' for v in avg.loc[name]], textposition='inside',
                            hovertemplate=name + ': %{y:.1f}%<extra></extra>'))
    fb.update_layout(barmode='stack', height=400, template='plotly_white', showlegend=False,
                     title='Average capital vs risk share', yaxis_title='%', margin=dict(l=10, r=10, t=40, b=10))
    c2.plotly_chart(fb, width='stretch')
    if S.use_target:
        st.caption(f"Average gross exposure {res['impl']['Average gross exposure']:.0%}; "
                   f"at the leverage cap on {strat['at_cap'].mean():.0%} of days.")

with tab_risk:
    def dd_fig():
        f = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08,
                          subplot_titles=('Realised 3-month volatility (% p.a.)', 'Drawdown from previous peak (%)'))
        for r, name, color in [(r_s, 'Strategy', C_STRAT), (r_b, bench_name, C_BENCH)]:
            f.add_trace(go.Scatter(x=r.index, y=r.rolling(63).std() * np.sqrt(252) * 100, name=name,
                                   line=dict(color=color, width=2), legendgroup=name,
                                   hovertemplate='%{y:.2f}%'), 1, 1)
            f.add_trace(go.Scatter(x=r.index, y=E.drawdown(r) * 100, name=name, showlegend=False,
                                   line=dict(color=color, width=2), legendgroup=name,
                                   hovertemplate='%{y:.2f}%'), 2, 1)
        f.update_layout(height=560, hovermode='x unified', template='plotly_white',
                        legend=dict(orientation='h', y=1.1), margin=dict(l=10, r=10, t=60, b=10))
        return f
    st.plotly_chart(dd_fig(), width='stretch')
    rows = {}
    for q in [0.05, 0.01]:
        for name, r in [('Strategy', r_s), (bench_name, r_b)]:
            var = r.quantile(q)
            rows.setdefault(f'{1 - q:.0%} daily VaR', {})[name] = f'{var:.2%}'
            rows.setdefault(f'{1 - q:.0%} daily expected shortfall', {})[name] = f'{r[r <= var].mean():.2%}'
    st.markdown('**Daily tail risk (historical)**')
    st.dataframe(pd.DataFrame(rows).T, width='content')

with tab_years:
    yearly = pd.DataFrame({'Strategy': (1 + r_s).groupby(r_s.index.year).prod() - 1,
                           bench_name: (1 + r_b).groupby(r_b.index.year).prod() - 1})
    fy = go.Figure()
    for name, color in [('Strategy', C_STRAT), (bench_name, C_BENCH)]:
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
    attrib['Total'] = attrib.sum()
    c1, c2 = st.columns(2)
    c1.markdown('**Return attribution (% p.a., sum of daily contributions)**')
    c1.dataframe((attrib * 100).round(2).rename('% p.a.'), width='stretch')
    c2.markdown('**Implementation**')
    impl = res['impl']
    c2.dataframe(pd.Series({'Annual turnover (× NAV)': f"{impl['Annual turnover (x NAV)']:.2f}",
                            'Cost drag (p.a.)': f"{impl['Transaction cost drag (p.a.)']:.3%}",
                            'Average gross exposure': f"{impl['Average gross exposure']:.0%}",
                            'Average cash weight': f"{impl['Average cash weight']:.1%}"}, name='value'),
                 width='stretch')
    c2.caption('Turnover and cost drag exclude the initial purchase.')

with tab_method:
    st.markdown(f"""
**Same calculations as the notebook.** `engine.py` contains the functions `target_weights`,
`rebalance_flags`, `backtest`, `run_strategy` and `perf_stats` copied unchanged from
`{NOTEBOOK_NAME}`. With the default settings and the full period, the app reproduces the
prospectus figures.

**Data.** Daily Xetra closing prices and distributions from Yahoo Finance (yfinance); total returns
built as r = (Pₜ + Dₜ)/Pₜ₋₁ − 1. Risk-free rate: ECB deposit facility rate (FRED {E.RF_SERIES}), ACT/360.
Download {E.START_DATE} to {E.END_DATE}; the first year is a warm-up for the volatility estimates.
Rows with a missing quote are dropped ({info['dropped_rows']} rows). The download is cached for 24 hours.

**Allocation rule.** At each rebalancing close, weight wᵢ = (1/σᵢ) / Σⱼ(1/σⱼ), with σ estimated from daily
returns over the chosen window. Holdings drift between rebalancing dates. Long-only and fully invested,
unless a volatility target is switched on: the inverse-vol portfolio is then scaled to the target, capped at the
maximum gross exposure, and borrowing costs the ECB rate plus the funding spread.

**No look-ahead.** Weights use data up to the trading day's close and earn returns from the next day
(lag 1). With "Next day (lag 2)" trades are executed one day after the signal.

**Benchmark.** Equity share in iShares Core MSCI World (EUNL), the rest in iShares Core € Govt Bond (EUNH),
rebalanced monthly, before costs.

**Limitations.** A backtest over one sample with one severe stress episode (2022). Choosing the best settings
after looking at the results would be overfitting: the app is meant to show sensitivity, not to pick parameters.

Fictional asset manager created for a university assignment. Not investment advice. [Source code]({GITHUB_URL})
""")
