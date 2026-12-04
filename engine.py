"""
Calculation engine of the Elbtor All-Weather Reserve app.

The data, strategy and performance functions below are copied unchanged from the group notebook
`2270_FM_Elbtor_AllWeather_vFINAL.ipynb`. What is added for the app:
  * the data download is wrapped in functions (`download_raw`, `build_returns`) so the app can cache it;
  * `evaluate`, `holding_table`, `period_table` and `regime_stats` bundle notebook cells
    the notebook's Table 2, 2b, 2c and 4 cells so they can be rerun with the user's assumptions.
With the default assumptions the app reproduces the notebook's (and the prospectus') numbers.
"""
import numpy as np
import pandas as pd

# --- Section 1: parameters (base case, identical to the notebook) ------------------
START_DATE = '2013-01-01'
END_DATE = '2026-10-31'
WARMUP_DAYS = 252
EVAL_START = '2016-10-31'   # headline window: invest at the close of 31 Oct 2016 -> Nov 2016 - Oct 2026

TICKERS = {'equity':     'EUNL.DE',   # iShares Core MSCI World UCITS ETF (Acc), EUR
           'bonds':      'EXHC.DE',   # iShares eb.rexx Government Germany 2.5-5.5yr UCITS ETF (DE)
           'gold':       '4GLD.DE',   # Xetra-Gold (Deutsche Boerse Commodities), EUR
           'bond_broad': 'EUNH.DE',   # iShares Core EUR Govt Bond UCITS ETF (benchmark bonds)
           'bond_short': 'EXHB.DE'}   # eb.rexx Government Germany 1.5-2.5yr (robustness / first design)
STRATEGY_ASSETS = ['equity', 'bonds', 'gold']
RF_SERIES = 'ECBDFR'

VOL_WINDOW = 60
REBAL_FREQ = 'M'
SIGNAL_LAG = 1      # weights traded on day t use returns up to t-1 (vFINAL); 0 = same close, not executable
TC_BPS = 5
TARGET_VOL = None
MAX_GROSS = 1.0
FUNDING_SPREAD = 0.005
FUNDING_FLOOR = True

BENCH_WEIGHTS = {'equity': 0.30, 'bond_broad': 0.70}
BENCH_FREQ = 'M'

HOLDING_YEARS = 3                  # recommended minimum holding period (strategic reserve)
MGMT_FEE_ILLUSTRATIVE = 0.003      # illustrative management fee (not part of the backtest)
GOLD_CUSTODY_PA = 0.003            # Xetra-Gold custody fee 0.025% per month; sensitivity only

LABELS = {'equity': 'MSCI World (EUR)', 'bonds': 'German govt 2.5-5.5y', 'gold': 'Xetra-Gold',
          'bond_short': 'German govt 1.5-2.5y', 'bond_broad': 'Euro govt (all maturities)'}


# --- Section 2: data, total returns, risk-free rate --------------------------------
def download_raw(start=START_DATE, end=END_DATE):
    """Traded closes and distributions from Yahoo Finance, ECB deposit rate from FRED.
    Returns (close_raw, divs, rf_raw) exactly as built in notebook cell c006."""
    import yfinance as yf
    end_exclusive = (pd.Timestamp(end) + pd.Timedelta(days=1)).strftime('%Y-%m-%d')
    raw = yf.download(list(TICKERS.values()), start=start, end=end_exclusive,
                      interval='1d', auto_adjust=False, progress=False)
    close_raw = raw['Close'].copy()
    if close_raw.index.tz is not None:
        close_raw.index = close_raw.index.tz_localize(None)
    missing = [t for t in TICKERS.values() if t not in close_raw.columns or close_raw[t].isna().all()]
    if missing:
        raise RuntimeError(f'Yahoo Finance returned no prices for {missing}')

    divs = pd.DataFrame(0.0, index=close_raw.index, columns=close_raw.columns)
    for tkr in close_raw.columns:
        d = yf.Ticker(tkr).dividends
        if len(d) == 0:
            continue
        if d.index.tz is not None:
            d.index = d.index.tz_localize(None)
        d.index = d.index.normalize()
        d = d[(d.index >= close_raw.index[0]) & (d.index <= close_raw.index[-1])]
        for date, amount in d.items():
            pos = close_raw.index.searchsorted(date)
            if pos < len(divs):
                divs.iloc[pos, divs.columns.get_loc(tkr)] += amount

    url = f'https://fred.stlouisfed.org/graph/fredgraph.csv?id={RF_SERIES}'
    rf_raw = pd.read_csv(url, index_col=0, parse_dates=True)
    rf_raw = pd.to_numeric(rf_raw.iloc[:, 0], errors='coerce').dropna()
    return close_raw, divs, rf_raw


def build_returns(close_raw, divs, rf_raw):
    """Notebook cells c007, c008 and c011: sleeve names, cleaning, total returns, rf on trading days."""
    names = {v: k for k, v in TICKERS.items()}
    close_raw = close_raw.rename(columns=names)[list(TICKERS)]
    divs = divs.rename(columns=names)[list(TICKERS)]

    first_common = close_raw.apply(lambda s: s.first_valid_index()).max()
    prices = close_raw.loc[first_common:]
    n_before = len(prices)
    prices = prices.dropna()
    cum_divs = divs.loc[first_common:].cumsum()
    divs_c = cum_divs.loc[prices.index].diff().fillna(0)
    rets = ((prices + divs_c) / prices.shift(1) - 1).dropna()

    rf_ann = rf_raw.reindex(rf_raw.index.union(rets.index)).ffill().reindex(rets.index)   # % p.a.
    days = rets.index.to_series().diff().dt.days.fillna(1)
    rf_daily = (rf_ann.shift(1).bfill() / 100) * days / 360
    rf_daily.name = 'rf'
    info = {'first_common': first_common, 'dropped_rows': n_before - len(prices),
            'n_days': len(rets), 'first': rets.index[0], 'last': rets.index[-1]}
    return rets, rf_ann, rf_daily, info


# --- Section 3: the strategy (verbatim from notebook cell c013) ----------------------
def target_weights(r, window, target_vol=None, max_gross=1.0):
    """Inverse-volatility weights using returns up to and including day t.
    r: DataFrame of daily simple returns, one column per asset.
    target_vol=None -> fully invested (weights sum to 1); otherwise scaled to the target, capped."""
    cols = list(r.columns)
    vol = r.rolling(window).std() * np.sqrt(252)                 # annualized vol of each asset
    inv_vol = 1 / vol
    w = inv_vol.div(inv_vol.sum(axis=1), axis=0)                 # inverse-vol weights, sum to 1
    cov = {(a, b): r[a].rolling(window).cov(r[b]) * 252 for a in cols for b in cols}
    port_var = sum(w[a] * w[b] * cov[(a, b)] for a in cols for b in cols)
    port_vol = np.sqrt(port_var)                                 # ex-ante vol of the unlevered portfolio
    if target_vol is None:
        scale = pd.Series(1.0, index=r.index).where(port_vol.notna())
    else:
        scale = (target_vol / port_vol).clip(upper=max_gross)    # leverage needed, capped
    weights = w.mul(scale, axis=0)
    risk_contrib = pd.DataFrame({a: w[a] * sum(w[b] * cov[(a, b)] for b in cols) for a in cols}
                                ).div(port_var, axis=0)          # shares of portfolio variance
    return weights, scale, port_vol, risk_contrib


def rebalance_flags(index, freq):
    """True on the last trading day of each period ('D', 'W' or 'M')."""
    if freq == 'D':
        return pd.Series(True, index=index)
    period = pd.Series(index.to_period(freq), index=index)
    return period != period.shift(-1)


def backtest(rets, target_w, rf_ann, rebal, tc=0.0, spread=0.0, floor_borrow=True, start=None, hold_fee=None):
    """Day-by-day simulation of a portfolio of ETFs plus a cash/borrowing leg.
    rets      daily simple returns (one column per asset)
    target_w  target weights decided at each close (NaN = not yet available)
    rf_ann    risk-free rate in % p.a.;  rebal: True on rebalancing days
    hold_fee  optional dict {asset: annual holding fee}, deducted daily (ACT/365) from that holding
    Holdings drift between rebalancing days. The initial purchase is made at the close of the first rebalancing day
    and its cost is part of the FIRST evaluated return (return base = the 1 EUR before costs). Returns a DataFrame
    with NAV, returns, end-of-day weights, turnover and a return attribution."""
    dates = rets.index
    R = rets.values
    W = target_w.reindex(index=dates, columns=rets.columns).values
    valid = ~np.isnan(W).any(axis=1)
    reb = rebal.reindex(dates).fillna(False).values.astype(bool) & valid
    if start is not None:                               # the first investment is made on the first valid day on/after `start`,
        reb = reb & (dates >= pd.Timestamp(start))      # whatever the rebalancing frequency, so that variants start on the same day
        reb[int(np.argmax(valid & (dates >= pd.Timestamp(start))))] = True
    start_i = int(np.argmax(reb))                       # first valid rebalancing day = inception
    days = dates.to_series().diff().dt.days.fillna(0).values
    rf_prev = (rf_ann.reindex(dates).shift(1).bfill() / 100).values
    fee_vec = np.array([(hold_fee or {}).get(c, 0.0) for c in rets.columns])

    n, k = R.shape
    nav = np.full(n, np.nan); w_eod = np.full((n, k), np.nan); cash_w = np.full(n, np.nan)
    turnover = np.zeros(n); cost = np.zeros(n); c_assets = np.zeros((n, k)); c_cash = np.zeros(n)
    hold = np.zeros(k)       # euro value held in each asset
    cash = 1.0               # start with 1 EUR in cash, invested at the first close
    for i in range(start_i, n):
        v_prev = 1.0 if i <= start_i + 1 else nav[i - 1]          # the first return is measured from the 1 EUR before entry costs
        if i > start_i:
            pnl_assets = hold * (R[i] - fee_vec * days[i] / 365)       # market moves of day i (net of any holding fee)
            if cash >= 0:
                cash_rate = rf_prev[i]                                 # deposit at rf
            else:
                cash_rate = (max(rf_prev[i], 0) if floor_borrow else rf_prev[i]) + spread
            pnl_cash = cash * cash_rate * days[i] / 360                # ACT/360 accrual
            hold = hold + pnl_assets
            cash = cash + pnl_cash
            c_assets[i] = pnl_assets / v_prev
            c_cash[i] = pnl_cash / v_prev
        v = hold.sum() + cash
        if reb[i]:                                                     # trade at today's close
            c = 0.0                                                    # costs reduce the invested capital:
            for _ in range(6):                                         # c depends on the trade, the trade on c
                c = tc * np.abs(W[i] * (v - c) - hold).sum()
            new_hold = W[i] * (v - c)
            traded = np.abs(new_hold - hold).sum()
            hold = new_hold
            cash = (v - c) - hold.sum()                                # 0 when the weights sum to 100%
            turnover[i] = traded / v
            cost[i] = c / v_prev
            v = v - c
        nav[i] = v
        w_eod[i] = hold / v
        cash_w[i] = cash / v

    out = pd.DataFrame(w_eod, index=dates, columns=['w_' + c for c in rets.columns])
    out.insert(0, 'nav', nav)
    ret = out['nav'].pct_change()
    ret.iloc[start_i + 1] = nav[start_i + 1] / 1.0 - 1.0              # includes the entry cost
    out['ret'] = ret
    out['cash_w'] = cash_w
    out['gross'] = np.abs(w_eod).sum(axis=1)
    out['turnover'] = turnover
    out['cost'] = cost
    for j, c in enumerate(rets.columns):
        out['contrib_' + c] = c_assets[:, j]
    out['contrib_cash'] = c_cash
    return out.iloc[start_i:]


def run_strategy(rets, rf_ann, assets=STRATEGY_ASSETS, window=VOL_WINDOW, target_vol=TARGET_VOL,
                 max_gross=MAX_GROSS, freq=REBAL_FREQ, tc_bps=TC_BPS, spread=FUNDING_SPREAD,
                 floor_borrow=FUNDING_FLOOR, signal_lag=SIGNAL_LAG, trade_delay=0, hold_fee=None, start=None):
    """Builds target weights for the chosen assets and runs the backtest on all sleeves.
    signal_lag   the weights traded on day t use returns up to day t - signal_lag
    trade_delay  variant: the order is placed this many trading days after the rebalancing day"""
    w, scale, port_vol, rc = target_weights(rets[assets], window, target_vol, max_gross)
    w = w.shift(signal_lag)
    W = pd.DataFrame(0.0, index=rets.index, columns=rets.columns)
    W[assets] = w
    flags = rebalance_flags(rets.index, freq)
    if trade_delay:
        flags = flags.shift(trade_delay, fill_value=False)
        if start is not None:                     # the delayed order is placed `trade_delay` trading days after the signal date
            start = rets.index[rets.index.searchsorted(pd.Timestamp(start)) + trade_delay]
    res = backtest(rets, W, rf_ann, flags, tc=tc_bps / 1e4, spread=spread, floor_borrow=floor_borrow,
                   start=start, hold_fee=hold_fee)
    res['target_scale'] = scale.shift(signal_lag).reindex(res.index)
    res['at_cap'] = (res['target_scale'] >= max_gross - 1e-9) if target_vol is not None else np.nan
    res['exante_vol'] = (port_vol * scale).shift(signal_lag).reindex(res.index)
    for a in assets:
        res['rc_' + a] = rc[a].shift(signal_lag).reindex(res.index)
    return res


# --- Section 5: performance measures (verbatim from notebook cell c018) ---------------
def max_drawdown(r):
    """Largest peak-to-trough fall; the starting value 1 counts as a possible peak."""
    w = np.r_[1.0, (1 + r).cumprod().values]
    return float((1 - w / np.maximum.accumulate(w)).max())


def perf_stats(r, rf, rb=None):
    """Annualized performance measures of daily returns r (Series), risk-free rf, benchmark rb."""
    ex = r - rf
    wealth = (1 + r).cumprod()
    s = {'Annualized average return': r.mean() * 252,
         'CAGR': wealth.iloc[-1] ** (252 / len(r)) - 1,
         'Volatility': r.std() * np.sqrt(252),
         'Sharpe ratio': ex.mean() * 252 / (ex.std() * np.sqrt(252)) if ex.std() > 0 else np.nan,
         'Maximum drawdown': max_drawdown(r)}
    if rb is not None:
        exb = rb - rf
        beta = ex.cov(exb) / exb.var()
        alpha_d = ex.mean() - beta * exb.mean()
        resid = ex - alpha_d - beta * exb
        n = len(ex)
        se_alpha = resid.std(ddof=2) * np.sqrt(1 / n + exb.mean()**2 / ((exb - exb.mean())**2).sum())
        active = r - rb
        s.update({'Alpha (p.a.)': alpha_d * 252,
                  'Alpha t-stat': alpha_d / se_alpha,
                  'Beta': beta,
                  'Information ratio': alpha_d * 252 / (resid.std() * np.sqrt(252)),
                  'Alternative IR (active return / tracking error)': active.mean() * 252 / (active.std() * np.sqrt(252)),
                  'Tracking error': active.std() * np.sqrt(252)})
    return pd.Series(s)


PCT_ROWS = ['Annualized average return', 'CAGR', 'Volatility', 'Maximum drawdown', 'Alpha (p.a.)',
            'Tracking error', 'Return above cash (CAGR difference)']


def drawdown(r):
    """Drawdown path from the running peak; the starting value 1 counts as a possible peak."""
    w = np.r_[1.0, (1 + r).cumprod().values]
    return pd.Series(w[1:] / np.maximum.accumulate(w)[1:] - 1, index=r.index)


# --- Inception rule (notebook cell c014) ---------------------------------------------
def inception_date(rets, eval_start=None):
    """First month-end after a full warm-up year (notebook: FULL_INCEPTION) that lies in the month before
    eval_start or later, so that the first return falls in the month of eval_start.
    eval_start=None gives FULL_INCEPTION. The notebook's headline rule is headline_inception()."""
    month_ends = rebalance_flags(rets.index, 'M')
    eligible = (np.arange(len(rets)) >= WARMUP_DAYS) & month_ends.values
    if eval_start is not None:
        eligible &= rets.index.to_period('M') >= pd.Period(pd.Timestamp(eval_start), 'M') - 1
    return rets.index[eligible][0]


def headline_inception(rets):
    """Exactly notebook cell c014: INCEPTION = first eligible month-end with date >= EVAL_START."""
    month_ends = rebalance_flags(rets.index, 'M')
    eligible = (np.arange(len(rets)) >= WARMUP_DAYS) & month_ends.values
    return rets.index[eligible & (rets.index >= pd.Timestamp(EVAL_START))][0]


HEADLINE_START = (pd.Timestamp(EVAL_START) + pd.Timedelta(days=1)).strftime('%Y-%m-%d')   # '2016-11-01'


def bench_weight_frame(rets, bench_weights):
    W_bench = pd.DataFrame(0.0, index=rets.index, columns=rets.columns)
    for sleeve, w in bench_weights.items():
        W_bench[sleeve] = w
    return W_bench


# --- Sections 3-5 for one window (notebook cells c014, c016, c018) -------------------
def evaluate(rets, rf_ann, rf_daily, strategy_kw=None, bench_weights=None, eval_start=None, eval_end=None,
             mgmt_fee=0.0, inception=None):
    """Runs strategy, 30/70 benchmark and cash from a common inception: Table 2 of the notebook.
    mgmt_fee (p.a.) is deducted daily from the strategy as in notebook cell c038 (r_s - fee / 252);
    0 = backtest as reported. Cutting the data at eval_end does not change earlier results."""
    strategy_kw = strategy_kw or {}
    bench_weights = bench_weights or BENCH_WEIGHTS
    if eval_end is not None:
        rets = rets.loc[:pd.Timestamp(eval_end)]
    if inception is None:
        inception = inception_date(rets, eval_start)

    strat = run_strategy(rets, rf_ann, start=inception, **strategy_kw)
    r_s = strat['ret'].dropna() - mgmt_fee / 252
    # 30/70 net of the same trading cost; with a delayed order it uses the same trading calendar (notebook bench_returns)
    delay = strategy_kw.get('trade_delay', 0)
    flags = rebalance_flags(rets.index, BENCH_FREQ)
    b_start = inception
    if delay:
        flags = flags.shift(delay, fill_value=False)
        b_start = rets.index[rets.index.searchsorted(inception) + delay]
    bench = backtest(rets, bench_weight_frame(rets, bench_weights), rf_ann, flags,
                     tc=strategy_kw.get('tc_bps', TC_BPS) / 1e4, start=b_start)
    r_b = bench['ret'].dropna()
    rf_s = rf_daily.loc[r_s.index]
    r_c = rf_s.copy()                             # cash benchmark = the risk-free accrual itself
    r_eq = rets['equity'].loc[r_s.index]

    stats_s = perf_stats(r_s, rf_s, r_b)
    stats_b = perf_stats(r_b, rf_s)
    stats_c = perf_stats(r_c, rf_s)
    table = pd.DataFrame({'Strategy': stats_s, 'Benchmark': stats_b, 'Cash': stats_c}).reindex(stats_s.index)
    table.loc['Beta', 'Benchmark'] = 1.0                      # beta of the benchmark to itself
    table.loc['Beta vs MSCI World (EUR)'] = [(r_s - rf_s).cov(r_eq - rf_s) / (r_eq - rf_s).var(),
                                             (r_b - rf_s).cov(r_eq - rf_s) / (r_eq - rf_s).var(), np.nan]
    table.loc['Return above cash (CAGR difference)'] = [stats_s['CAGR'] - stats_c['CAGR'],
                                                        stats_b['CAGR'] - stats_c['CAGR'], np.nan]
    years = len(r_s) / 252
    impl = {'Annual turnover (x NAV)': strat['turnover'].iloc[1:].sum() / years,
            'Transaction cost drag (p.a.)': strat['cost'].iloc[1:].sum() / years,
            'Average gross exposure': strat['gross'].mean(),
            'Average cash weight': strat['cash_w'].mean()}
    return {'inception': inception, 'strat': strat, 'bench': bench, 'r_s': r_s, 'r_b': r_b,
            'r_c': r_c, 'rf_s': rf_s, 'table': table, 'impl': impl}


# --- Table 2b: standard periods (notebook cell c021) ---------------------------------
def period_table(rets, rf_ann, rf_daily, strategy_kw=None, bench_weights=None, eval_end=None, mgmt_fee=0.0):
    """Last 3, 5 and 10 years and the full period since Feb 2014, all ending at eval_end."""
    if eval_end is not None:
        rets = rets.loc[:pd.Timestamp(eval_end)]
    month_ends = rebalance_flags(rets.index, 'M')
    period_end = rets.index[-1]

    def last_month_end_before(years):
        target = (period_end + pd.offsets.MonthEnd(0)) - pd.DateOffset(years=years)
        cands = rets.index[month_ends.values & (rets.index <= target)]
        return cands[-1] if len(cands) else None             # not enough history for this period

    full = inception_date(rets)
    periods = {'3 years': last_month_end_before(3), '5 years': last_month_end_before(5),
               '10 years': last_month_end_before(10), 'Full period': full}
    rows = {}
    for pname, inc in periods.items():
        if inc is None or inc < full:
            continue
        ev = evaluate(rets, rf_ann, rf_daily, strategy_kw, bench_weights, inception=inc, mgmt_fee=mgmt_fee)
        for lab, r in [('Strategy', ev['r_s']), ('Benchmark', ev['r_b']), ('Cash', ev['r_c'])]:
            st_ = perf_stats(r, ev['r_c'])
            rows[(f"{pname}: {ev['r_s'].index[0]:%b %Y} – {ev['r_s'].index[-1]:%b %Y}", lab)] = {
                'CAGR': st_['CAGR'], 'Volatility': st_['Volatility'], 'Sharpe': st_['Sharpe ratio'],
                'Max drawdown': st_['Maximum drawdown']}
    return pd.DataFrame(rows).T


# --- Table 2c / Figure 7: holding periods (notebook cell c023) -----------------------
def rolling_ann_return(r, h):
    w = (1 + r).cumprod()
    return (w / w.shift(h)) ** (252 / h) - 1


def holding_table(series, holding_years=HOLDING_YEARS):
    """series: dict label -> daily returns over the same days, must contain 'Cash'.
    Returns (rolling annualized returns, summary table) as in notebook Table 2c."""
    H = int(holding_years * 252)
    roll = pd.DataFrame({k: rolling_ann_return(v, H) for k, v in series.items()}).dropna()
    table = pd.DataFrame({'Worst': roll.min(), 'Median': roll.median(), 'Best': roll.max(),
                          'Share of periods with a gain': (roll > 0).mean()})
    for k in series:
        if k != 'Cash':
            table.loc[k, 'Share of periods beating cash'] = (roll[k] > roll['Cash']).mean()
    return roll, table


# --- Indicative risk class (notebook cell c025) ---------------------------------------
def indicative_risk_class(vol):
    bands = [0.005, 0.05, 0.12, 0.20, 0.30, 0.80]
    return 1 + sum(vol > b for b in bands)


# --- Table 4: performance by market regime (notebook vFINAL) ---------------------------
def regimes(rf_ann):
    """Negative ECB deposit rate (dates from the data), inflation shock 2022, normalisation since 2023."""
    neg = rf_ann[rf_ann < 0]
    a, b = neg.index[0], neg.index[-1]
    return {f'Deposit rate below 0% ({a:%b %Y} - {b:%b %Y})': (a, b),
            'Inflation shock (2022)': (pd.Timestamp('2022-01-01'), pd.Timestamp('2022-12-31')),
            'Normalisation (2023-)': (pd.Timestamp('2023-01-01'), pd.Timestamp('2100-12-31'))}


def regime_stats(series, rf_s, rf_ann, min_days=20):
    """series: dict label -> daily returns. Same formulas as notebook Table 4."""
    rows = {}
    for name, (a, b) in regimes(rf_ann).items():
        for lab, r in series.items():
            rr = r.loc[a:b]
            if len(rr) < min_days:
                continue
            rf_ = rf_s.loc[rr.index]
            exr = rr - rf_
            rows[(name, lab)] = {'CAGR': (1 + rr).prod() ** (252 / len(rr)) - 1,
                                 'Cumulative return': (1 + rr).prod() - 1,
                                 'Volatility': rr.std() * np.sqrt(252),
                                 'Sharpe': exr.mean() / exr.std() * np.sqrt(252) if exr.std() > 0 else np.nan,
                                 'Days': len(rr)}
    return pd.DataFrame(rows).T


# --- Section 9 (1): look-ahead test, as in the notebook -------------------------------
def lookahead_test(rets, rf_ann, inception, strategy_kw=None):
    """Alter every return after a cut-off date; the NAV up to that date must be unchanged."""
    strategy_kw = strategy_kw or {}
    nav = run_strategy(rets, rf_ann, start=inception, **strategy_kw)['nav']
    cut = nav.index[len(nav) // 2]
    rets_mod = rets.copy()
    rets_mod.loc[rets_mod.index > cut] = rets_mod.loc[rets_mod.index > cut] * -3 + 0.01
    nav_mod = run_strategy(rets_mod, rf_ann, start=inception, **strategy_kw)['nav']
    return bool(np.allclose(nav_mod.loc[:cut], nav.loc[:cut])), cut


def information_set_test(rets, signal_lag=SIGNAL_LAG):
    """Notebook vFINAL test (1a): change every return from a rebalancing day d onwards;
    the weights traded up to and including d must not change. Returns (passed, d)."""
    def traded_weights(rets_in, lag):
        w_, _, _, _ = target_weights(rets_in[STRATEGY_ASSETS], VOL_WINDOW, TARGET_VOL, MAX_GROSS)
        return w_.shift(lag)
    reb = rebalance_flags(rets.index, REBAL_FREQ).values & traded_weights(rets, signal_lag).notna().all(axis=1).values
    d = rets.index[reb][len(rets.index[reb]) // 2]
    mod = rets.copy()
    mod.loc[mod.index >= d] = mod.loc[mod.index >= d] * -3 + 0.01
    ok = np.allclose(traded_weights(mod, signal_lag).loc[:d].values, traded_weights(rets, signal_lag).loc[:d].values,
                     equal_nan=True)
    return bool(ok), d


def fmt_value(row, x):
    if pd.isna(x):
        return '–'
    return f'{x:.2%}' if row in PCT_ROWS else f'{x:.2f}'
