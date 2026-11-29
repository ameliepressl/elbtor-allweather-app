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

# Prospectus Table 2 (base case, Feb 2014 - Oct 2026) as printed: (value, decimals shown, kind).
# The "Notebook check" tab recomputes the base case and compares it with these numbers.
# If the group updates the prospectus, update this one dictionary.
PROSPECTUS = {
    ('Strategy', 'Annualized average return'): (2.65, 2, 'pct'),
    ('Strategy', 'CAGR'): (2.63, 2, 'pct'),
    ('Strategy', 'Volatility'): (3.35, 2, 'pct'),
    ('Strategy', 'Sharpe ratio'): (0.60, 2, 'num'),
    ('Strategy', 'Alpha (p.a.)'): (0.55, 2, 'pct'),
    ('Strategy', 'Alpha t-stat'): (0.81, 2, 'num'),
    ('Strategy', 'Beta'): (0.38, 2, 'num'),
    ('Strategy', 'Information ratio'): (0.23, 2, 'num'),
    ('Strategy', 'IR (active return / tracking error)'): (-0.40, 2, 'num'),
    ('Strategy', 'Tracking error'): (4.46, 2, 'pct'),
    ('Strategy', 'Maximum drawdown'): (8.9, 1, 'pct'),
    ('Strategy', 'Beta vs MSCI World (EUR)'): (0.10, 2, 'num'),
    ('Strategy', 'Average risk-free rate'): (0.65, 2, 'pct'),
    ('Benchmark', 'Annualized average return'): (4.44, 2, 'pct'),
    ('Benchmark', 'CAGR'): (4.35, 2, 'pct'),
    ('Benchmark', 'Volatility'): (6.07, 2, 'pct'),
    ('Benchmark', 'Sharpe ratio'): (0.62, 2, 'num'),
    ('Benchmark', 'Maximum drawdown'): (17.6, 1, 'pct'),
    ('Benchmark', 'Beta vs MSCI World (EUR)'): (0.31, 2, 'num'),
}
# ----------------------------------------------------------------------------------

C_STRAT, C_BENCH = '#0B2545', '#8DA9C4'
C_BASE = '#7A7A7A'
C_CASH = '#5E8C61'
CASH_NAME = 'Cash (ECB deposit rate)'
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


@st.cache_data(show_spinner='Checking the base case against the notebook …')
def notebook_check():
    """Base case over the notebook's full sample, compared with the prospectus, plus the look-ahead test."""
    rets, rf_ann, rf_daily, _ = get_data()
    full = E.evaluate(rets, rf_ann, rf_daily)          # notebook defaults, no user input
    passed_la, cut = E.lookahead_test(rets, rf_ann, full['inception'])
    rows = []
    for (col, row), (ref, dec, kind) in PROSPECTUS.items():
        val = full['table'].loc[row, col] * (100 if kind == 'pct' else 1)
        tol = 0.5 * 10 ** (-dec) + 1e-9                  # half a unit of the last printed digit
        diff = val - ref
        status = '✓' if abs(diff) <= tol else ('≈' if abs(diff) <= 4 * tol else '✗')
        unit = '%' if kind == 'pct' else ''
        rows.append({'Portfolio': col, 'Measure': row, 'Prospectus': f'{ref:.{dec}f}{unit}',
                     'App (recomputed)': f'{val:.{dec + 2}f}{unit}', 'Match': status})
    tbl = pd.DataFrame(rows)
    r = full['r_s']
    return tbl, passed_la, cut, r.index[0], r.index[-1], len(r)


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
    st.radio('Trade execution', [1, 2], key='lag',
             format_func={1: 'Same-day close (lag 1)', 2: 'Next-day close (lag 2)'}.get,
             help='Weights are computed from data up to a day\'s closing price. Same-day close: the trade is '
                  'executed in that day\'s Xetra closing auction (base case, as in the notebook). Next-day close: '
                  'the trade is executed one trading day later, again at the closing price.')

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
chk_tbl, chk_la, chk_cut, chk_first, chk_last, chk_n = notebook_check()
n_ok = (chk_tbl['Match'] == '✓').sum()
if is_base:
    st.info(f'You are looking at the **prospectus base case**. Over the full period it reproduces '
            f'**{n_ok} of {len(chk_tbl)}** figures of prospectus Table 2 '
            f'(see the *Notebook check* tab).', icon='📘')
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
        # difference of the DISPLAYED (rounded) values, so the tile never contradicts what it shows
        diff = round(v * 100, 2) - round(b * 100, 2) if pct else round(v, 2) - round(b, 2)
        delta = (f'{diff:+.2f} pp vs benchmark' if pct else f'{diff:+.2f} vs benchmark')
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
cum_c = cum_series(res['rf_s'], inc)          # cash earning the ECB deposit rate, ACT/360 (as in the notebook)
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
fig.add_trace(go.Scatter(x=cum_c.index, y=cum_c, name=CASH_NAME,
                         line=dict(color=C_CASH, width=2, dash='dash'), hovertemplate='%{y:.3f}'), 1, 1)
rel = (cum_s / cum_b - 1) * 100
fig.add_trace(go.Scatter(x=rel.index, y=rel, name='Strategy relative to benchmark (%)', fill='tozeroy',
                         line=dict(color=C_STRAT, width=1), fillcolor='rgba(11,37,69,0.35)',
                         hovertemplate='%{y:.1f}%', showlegend=False), 2, 1)
fig.add_hline(y=1, line=dict(color='#BBBBBB', width=1), row=1, col=1)
fig.update_yaxes(title_text='Value of €1', row=1, col=1)
fig.update_yaxes(title_text='Relative (%)', row=2, col=1)
fig.update_layout(height=560, hovermode='x unified', margin=dict(l=10, r=10, t=95, b=10),
                  legend=dict(orientation='h', y=1.02, yanchor='bottom', x=0), template='plotly_white',
                  title=dict(text=f'Cumulative performance: €1 invested at the close of {inc:%d %b %Y} '
                                  f'(both start at 1)', font_size=15,
                             y=0.98, yanchor='top'))
st.plotly_chart(fig, width='stretch')
st.caption(f"€1 grew to **€{cum_s.iloc[-1]:.2f}** with the strategy, **€{cum_b.iloc[-1]:.2f}** with the "
           f"benchmark and **€{cum_c.iloc[-1]:.2f}** in cash at the ECB deposit rate "
           f"({r_s.index[0]:%b %Y} – {r_s.index[-1]:%b %Y}, {len(r_s)} trading days). "
           f"Deepest fall from a peak: strategy {T.loc['Maximum drawdown', 'Strategy']:.1%}, cash "
           f"{-E.drawdown(res['rf_s']).min():.1%} (cash only lost through negative interest rates). "
           f"The lower panel compares with the 30/70 benchmark, which remains the reference for alpha and beta.")

# ---------------------------------------------------------------- tabs ------------
(tab_perf, tab_pay, tab_reg, tab_alloc, tab_risk, tab_years, tab_impl, tab_check,
 tab_method) = st.tabs(['Performance table', 'Foundation payout', 'Market regimes', 'Allocation', 'Risk',
                        'Calendar years', 'Costs & attribution', '✓ Notebook check', 'Methodology'])

with tab_perf:
    show = pd.DataFrame({'Your strategy': T['Strategy'], bench_name: T['Benchmark']})
    if not is_base:
        show['Base case (prospectus)'] = Tb['Strategy']
    rc = res['rf_s']                              # cash: return measures only, no risk-adjusted measures
    show[CASH_NAME] = pd.Series({'Annualized average return': rc.mean() * 252,
                                 'CAGR': (1 + rc).prod() ** (252 / len(rc)) - 1,
                                 'Volatility': rc.std() * np.sqrt(252),
                                 'Maximum drawdown': E.drawdown(rc).min() * -1})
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
    c2.caption('Cash earns the ECB deposit rate (accrued ACT/360), the same series used as the risk-free rate; '
               'risk-adjusted measures are not defined for it. '
               'Daily total returns, 252 days p.a. Average return = mean × 252; volatility = st. dev. × √252; '
               'Sharpe on excess returns over the ECB deposit rate; alpha and beta from regressing daily excess '
               'returns on the benchmark\'s; alpha annualized, beta not. Strategy net of costs, benchmark gross.')
    st.download_button('Download daily returns (CSV)',
                       pd.DataFrame({'strategy': r_s, 'benchmark': r_b, 'rf': res['rf_s']}).to_csv(),
                       'allweather_daily_returns.csv', 'text/csv')

with tab_pay:
    st.markdown('**Can the endowment fund its payouts?** A foundation pays out every year and must keep the '
                'real value of its capital. Choose a payout and see how the endowment would have evolved, '
                'paid out monthly at each month-end, with the strategy and with the benchmark.')
    c = st.columns(4)
    endow = c[0].number_input('Initial endowment (€ m)', min_value=1.0, max_value=1000.0, value=10.0,
                              step=1.0, key='pay_endow')
    rate = c[1].slider('Annual payout (%)', 0.0, 6.0, 3.5, 0.25, key='pay_rate')
    rule = c[2].radio('Payout rule', ['real', 'pct'], key='pay_rule',
                      format_func={'real': 'Fixed amount, rises with inflation',
                                   'pct': '% of current value'}.get,
                      help='Fixed amount: the payout in year 1 is the chosen % of the initial endowment and '
                           'then grows with inflation (stable budget for grantees). % of current value: the '
                           'payout moves with the markets.')
    infl = c[3].slider('Inflation (% p.a.)', 0.0, 5.0, 2.0, 0.25, key='pay_infl',
                       help='Constant assumption used to index the payout and to express values in real terms. '
                            'Actual euro-area inflation was far higher in 2022-23.')
    paths = {'Strategy': (E.payout_path(r_s, rate / 100, rule, infl / 100, endow), C_STRAT, 'solid'),
             bench_name: (E.payout_path(r_b, rate / 100, rule, infl / 100, endow), C_BENCH, 'solid')}
    if not is_base:
        paths['Base case (prospectus)'] = (E.payout_path(base['r_s'], rate / 100, rule, infl / 100, endow),
                                           C_BASE, 'dot')
    fp = go.Figure()
    for name, (p, color, dash) in paths.items():
        fp.add_trace(go.Scatter(x=p.index, y=p['real_value'], name=name,
                                line=dict(color=color, width=1.5 if dash == 'dot' else 2, dash=dash),
                                hovertemplate='€%{y:.2f}m'))
    fp.add_hline(y=endow, line=dict(color='#BBBBBB', width=1),
                 annotation_text='initial real value', annotation_position='bottom right')
    fp.update_layout(height=430, hovermode='x unified', template='plotly_white',
                     yaxis_title='€ m (real)', legend=dict(orientation='h', y=1.02, yanchor='bottom'),
                     title=dict(text='Real value of the endowment after payouts', y=0.98, yanchor='top'),
                     margin=dict(l=10, r=10, t=85, b=10))
    st.plotly_chart(fp, width='stretch')
    st.caption(f'Real values are in euros of {inc:%b %Y}, deflated with the chosen inflation rate.')

    def pay_summary(p):
        rv = p['real_value']
        return {'Final value (nominal, € m)': f"{p['value'].iloc[-1]:.2f}",
                'Final value (real, € m)': f"{rv.iloc[-1]:.2f}",
                'Real value vs start': f"{rv.iloc[-1] / endow - 1:+.1%}",
                'Lowest real value (€ m)': f"{rv.min():.2f}",
                'Largest fall in real value': f"{(1 - rv / rv.cummax()).max():.1%}",
                'Total paid out (nominal, € m)': f"{p['cum_paid'].iloc[-1]:.2f}",
                'Total paid out (real, € m)': f"{p['cum_real_paid'].iloc[-1]:.2f}"}
    c1, c2 = st.columns([1.3, 1])
    c1.dataframe(pd.DataFrame({n: pay_summary(p) for n, (p, _, _) in paths.items()}), width='stretch')
    ps, pb = paths['Strategy'][0], paths[bench_name][0]
    ks, kb = ps['real_value'].iloc[-1] / endow - 1, pb['real_value'].iloc[-1] / endow - 1
    fall_s = (1 - ps['real_value'] / ps['real_value'].cummax()).max()
    fall_b = (1 - pb['real_value'] / pb['real_value'].cummax()).max()
    verdict = ('preserved' if ks >= 0 else 'did not preserve')
    c2.markdown(
        f"With a **{rate:.2f}%** payout ({'indexed to' if rule == 'real' else 'as a share of current value, at'} "
        f"{infl:.2f}% inflation), the strategy **{verdict}** the real value of the endowment "
        f"({ks:+.1%}), against {kb:+.1%} for the benchmark.\n\n"
        f"Its largest fall in real value was **{fall_s:.1%}** against **{fall_b:.1%}**. "
        + ("This is the trade-off of the strategy: smaller setbacks for the trustees, but less return to fund "
           "payouts. " if (fall_s < fall_b and ks < kb) else
           "Here the strategy had both smaller setbacks and more capital left. " if (fall_s < fall_b) else
           "Here the strategy did not reduce the setbacks. ")
        + "Try the payout at which each portfolio just keeps its real value.")
    c2.caption('Payouts are taken from the portfolio at each month-end (1/12 of the annual amount). '
               'No taxes or fund-level fees beyond the modelled trading costs.')

with tab_reg:
    st.markdown('**Does the result depend on one period?** Performance in the four market regimes of the '
                'prospectus (Table 4), for the current settings. Periods are cut to the chosen evaluation window; '
                'partial periods are annualized.')
    series = {'Your strategy': r_s}
    if not is_base:
        series['Base case (prospectus)'] = base['r_s']
    series[bench_name] = r_b
    reg = E.regime_stats(series, rf_daily)
    if reg.empty:
        st.info('The selected period is too short for a regime breakdown.')
    else:
        colors = {'Your strategy': C_STRAT, 'Base case (prospectus)': C_BASE, bench_name: C_BENCH}
        fr = make_subplots(rows=1, cols=2, subplot_titles=('CAGR (% p.a.)', 'Sharpe ratio'), horizontal_spacing=0.08)
        regimes_present = list(dict.fromkeys(reg.index.get_level_values(0)))
        short = {k: k.split(' (')[0] + '<br>' + k.split(' (')[1].rstrip(')') for k in regimes_present}
        for lab in series:
            sub = reg.xs(lab, level=1).reindex(regimes_present)
            for j, (m, scale) in enumerate([('CAGR', 100), ('Sharpe', 1)], start=1):
                fr.add_trace(go.Bar(x=[short[k] for k in regimes_present], y=sub[m] * scale, name=lab,
                                    marker_color=colors[lab], marker_line=dict(color='white', width=2),
                                    showlegend=(j == 1), legendgroup=lab,
                                    hovertemplate=lab + ': %{y:.2f}<extra></extra>'), 1, j)
        fr.update_layout(barmode='group', height=460, template='plotly_white',
                         legend=dict(orientation='h', y=-0.2, yanchor='top', x=0),
                         margin=dict(l=10, r=10, t=40, b=40))
        st.plotly_chart(fr, width='stretch')
        tbl = reg.copy()
        tbl['CAGR'] = tbl['CAGR'].map('{:.2%}'.format)
        tbl['Volatility'] = tbl['Volatility'].map('{:.2%}'.format)
        tbl['Sharpe'] = tbl['Sharpe'].map('{:.2f}'.format)
        tbl['Days'] = tbl['Days'].astype(int)
        tbl.index = tbl.index.set_names(['Regime', 'Portfolio'])
        st.dataframe(tbl, width='stretch')
        sh = reg['Sharpe'].unstack()
        wins = [k.split(' (')[0] for k in regimes_present
                if sh.loc[k, 'Your strategy'] > sh.loc[k, bench_name]]
        st.markdown(f"Your strategy had a higher Sharpe ratio than the benchmark in **{len(wins)} of "
                    f"{len(regimes_present)}** regimes" + (f": {', '.join(wins)}." if wins else '.')
                    + ' A setting that only wins in one regime, such as the 2023- gold rally, is fragile.')
        st.caption('Same formulas as notebook Table 4: CAGR = compounded return annualized with 252 days; '
                   'Sharpe on daily excess returns over the ECB deposit rate × √252.')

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

with tab_check:
    st.markdown(f"**Is the app consistent with the notebook?** Independently of the settings on the left, the app "
                f"recomputes the base case over the notebook's full sample ({chk_first:%d %b %Y} – "
                f"{chk_last:%d %b %Y}, {chk_n} trading days) with the functions copied from `{NOTEBOOK_NAME}`, "
                f"and compares every figure of prospectus Table 2 with it.")
    c1, c2, c3 = st.columns(3)
    c1.metric('Figures matching the prospectus', f'{n_ok} / {len(chk_tbl)}')
    c2.metric('Look-ahead test (notebook 9.1)', 'passed' if chk_la else 'FAILED')
    c3.metric('Data used', 'live API' if info['source'] == 'live' else 'saved snapshot')

    def _style(col):
        return ['color: #1E7B34; font-weight: 600' if v == '✓' else
                'color: #B7791F; font-weight: 600' if v == '≈' else 'color: #B42318; font-weight: 600'
                for v in col]
    st.dataframe(chk_tbl.style.apply(_style, subset=['Match']), width='stretch', hide_index=True,
                 height=36 * (len(chk_tbl) + 1) + 3)
    st.caption(f"✓ = equal to the prospectus at the printed precision (difference at most half a unit of the last "
               f"digit); ≈ = within a few units of that digit, typically because Yahoo Finance revised historical "
               f"prices or distributions after the notebook was run; ✗ = different. Look-ahead test: all returns "
               f"after {chk_cut:%d %b %Y} are altered, and the strategy's value up to that date must stay the same.")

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
(lag 1, trade in the same day's closing auction). With "Next-day close (lag 2)" trades are executed one trading
day after the signal, again at the close. Value 1 is set at the close of the inception day (e.g. 31 Jan 2014);
the first return is that of the next trading day (e.g. 3 Feb 2014).

**Benchmark.** Equity share in iShares Core MSCI World (EUNL), the rest in iShares Core € Govt Bond (EUNH),
rebalanced monthly, before costs.

**Limitations.** A backtest over one sample with one severe stress episode (2022). Choosing the best settings
after looking at the results would be overfitting: the app is meant to show sensitivity, not to pick parameters.

Fictional asset manager created for a university assignment. Not investment advice. [Source code]({GITHUB_URL})
""")
