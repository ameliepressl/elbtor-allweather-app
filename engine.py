"""
Calculation engine of the Hanseatic All-Weather app.

Every function below is copied from the group notebook
`2270_FM_Elbtor_AllWeather_v5.ipynb` (Sections 1-5). Only two things are new:
  * the data download is wrapped in a function (`load_data`) so the app can cache it;
  * `inception_date` and `evaluate` bundle the notebook's Section 3-5 steps.
The formulas are unchanged, so the app's base case reproduces the prospectus numbers.
"""
import numpy as np
import pandas as pd

# --- Section 1: parameters (base case, identical to the notebook) ------------------
START_DATE = '2013-01-01'
END_DATE = '2026-10-31'
WARMUP_DAYS = 252

TICKERS = {'equity':     'EUNL.DE',   # iShares Core MSCI World UCITS ETF (Acc), EUR
           'bonds':      'EXHC.DE',   # iShares eb.rexx Government Germany 2.5-5.5yr UCITS ETF (DE)
           'gold':       '4GLD.DE',   # Xetra-Gold (Deutsche Boerse Commodities), EUR
           'bond_broad': 'EUNH.DE',   # iShares Core EUR Govt Bond UCITS ETF (benchmark bonds)
           'bond_short': 'EXHB.DE'}   # eb.rexx Government Germany 1.5-2.5yr (robustness / first design)
STRATEGY_ASSETS = ['equity', 'bonds', 'gold']
RF_SERIES = 'ECBDFR'

VOL_WINDOW = 60
REBAL_FREQ = 'M'
EXEC_LAG = 1
TC_BPS = 5
TARGET_VOL = None
MAX_GROSS = 1.0
FUNDING_SPREAD = 0.005
FUNDING_FLOOR = True

BENCH_WEIGHTS = {'equity': 0.30, 'bond_broad': 0.70}
BENCH_FREQ = 'M'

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
    """Inverse-volatility weights using returns up to and including day t."""
    cols = list(r.columns)
    vol = r.rolling(window).std() * np.sqrt(252)
    inv_vol = 1 / vol
    w = inv_vol.div(inv_vol.sum(axis=1), axis=0)
    cov = {(a, b): r[a].rolling(window).cov(r[b]) * 252 for a in cols for b in cols}
    port_var = sum(w[a] * w[b] * cov[(a, b)] for a in cols for b in cols)
    port_vol = np.sqrt(port_var)
    if target_vol is None:
        scale = pd.Series(1.0, index=r.index).where(port_vol.notna())
    else:
        scale = (target_vol / port_vol).clip(upper=max_gross)
    weights = w.mul(scale, axis=0)
    risk_contrib = pd.DataFrame({a: w[a] * sum(w[b] * cov[(a, b)] for b in cols) for a in cols}
                                ).div(port_var, axis=0)
    return weights, scale, port_vol, risk_contrib


def rebalance_flags(index, freq):
    """True on the last trading day of each period ('D', 'W' or 'M')."""
    if freq == 'D':
        return pd.Series(True, index=index)
    period = pd.Series(index.to_period(freq), index=index)
    return period != period.shift(-1)


def backtest(rets, target_w, rf_ann, rebal, tc=0.0, spread=0.0, floor_borrow=True, start=None):
    """Day-by-day simulation of a portfolio of ETFs plus a cash/borrowing leg (holdings drift)."""
    dates = rets.index
    R = rets.values
    W = target_w.reindex(index=dates, columns=rets.columns).values
    valid = ~np.isnan(W).any(axis=1)
    reb = rebal.reindex(dates).fillna(False).values.astype(bool) & valid
    if start is not None:
        reb = reb & (dates >= pd.Timestamp(start))
    start_i = int(np.argmax(reb))
    days = dates.to_series().diff().dt.days.fillna(0).values
    rf_prev = (rf_ann.reindex(dates).shift(1).bfill() / 100).values

    n, k = R.shape
    nav = np.full(n, np.nan); w_eod = np.full((n, k), np.nan); cash_w = np.full(n, np.nan)
    turnover = np.zeros(n); cost = np.zeros(n); c_assets = np.zeros((n, k)); c_cash = np.zeros(n)
    hold = np.zeros(k)
    cash = 1.0
    for i in range(start_i, n):
        v_prev = 1.0 if i == start_i else nav[i - 1]
        if i > start_i:
            pnl_assets = hold * R[i]
            if cash >= 0:
                cash_rate = rf_prev[i]
            else:
                cash_rate = (max(rf_prev[i], 0) if floor_borrow else rf_prev[i]) + spread
            pnl_cash = cash * cash_rate * days[i] / 360
            hold = hold + pnl_assets
            cash = cash + pnl_cash
            c_assets[i] = pnl_assets / v_prev
            c_cash[i] = pnl_cash / v_prev
        v = hold.sum() + cash
        if reb[i]:
            new_hold = W[i] * v
            traded = np.abs(new_hold - hold).sum()
            c = tc * traded
            hold = new_hold
            cash = v - hold.sum() - c
            turnover[i] = traded / v
            cost[i] = c / v_prev
            v = v - c
        nav[i] = v
        w_eod[i] = hold / v
        cash_w[i] = cash / v

    out = pd.DataFrame(w_eod, index=dates, columns=['w_' + c for c in rets.columns])
    out.insert(0, 'nav', nav)
    out['ret'] = out['nav'].pct_change()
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
                 floor_borrow=FUNDING_FLOOR, lag=EXEC_LAG, start=None):
    """Builds target weights for the chosen assets and runs the backtest on all sleeves."""
    w, scale, port_vol, rc = target_weights(rets[assets], window, target_vol, max_gross)
    w = w.shift(lag - 1)
    W = pd.DataFrame(0.0, index=rets.index, columns=rets.columns)
    W[assets] = w
    res = backtest(rets, W, rf_ann, rebalance_flags(rets.index, freq),
                   tc=tc_bps / 1e4, spread=spread, floor_borrow=floor_borrow, start=start)
    res['target_scale'] = scale.shift(lag - 1).reindex(res.index)
    res['at_cap'] = (res['target_scale'] >= max_gross - 1e-9) if target_vol is not None else np.nan
    res['exante_vol'] = (port_vol * scale).shift(lag - 1).reindex(res.index)
    for a in assets:
        res['rc_' + a] = rc[a].shift(lag - 1).reindex(res.index)
    return res


# --- Section 5: performance measures (verbatim from notebook cell c018) ---------------
def perf_stats(r, rf, rb=None):
    """Annualized performance measures of daily returns r (Series), risk-free rf, benchmark rb."""
    ex = r - rf
    wealth = (1 + r).cumprod()
    hwm = wealth.cummax()
    s = {'Annualized average return': r.mean() * 252,
         'CAGR': wealth.iloc[-1] ** (252 / len(r)) - 1,
         'Volatility': r.std() * np.sqrt(252),
         'Sharpe ratio': ex.mean() * 252 / (ex.std() * np.sqrt(252)),
         'Maximum drawdown': ((hwm - wealth) / hwm).max()}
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
                  'IR (active return / tracking error)': active.mean() * 252 / (active.std() * np.sqrt(252)),
                  'Tracking error': active.std() * np.sqrt(252)})
    return pd.Series(s)


PCT_ROWS = ['Annualized average return', 'CAGR', 'Volatility', 'Maximum drawdown', 'Alpha (p.a.)',
            'Tracking error', 'Average risk-free rate']


def drawdown(r):
    w = (1 + r).cumprod()
    return -(w.cummax() - w) / w.cummax()


# --- Sections 3-5 bundled for the app -----------------------------------------------
def inception_date(rets, eval_start=None):
    """Notebook rule: first month-end after a full warm-up year. The app may only move it later."""
    month_ends = rebalance_flags(rets.index, 'M')
    ok = (np.arange(len(rets)) >= WARMUP_DAYS) & month_ends.values
    if eval_start is not None:      # invest at the last close of the month before eval_start
        ok &= rets.index.to_period('M') >= pd.Period(pd.Timestamp(eval_start), 'M') - 1
    return rets.index[ok][0]


def evaluate(rets, rf_ann, rf_daily, strategy_kw=None, bench_weights=None, eval_start=None, eval_end=None):
    """Runs strategy and benchmark from a common inception and returns everything the app shows.
    Cutting the data at eval_end does not change earlier results (look-ahead test, notebook 9.1)."""
    strategy_kw = strategy_kw or {}
    bench_weights = bench_weights or BENCH_WEIGHTS
    if eval_end is not None:
        rets = rets.loc[:pd.Timestamp(eval_end)]
    inception = inception_date(rets, eval_start)

    strat = run_strategy(rets, rf_ann, start=inception, **strategy_kw)
    r_s = strat['ret'].dropna()

    W_bench = pd.DataFrame(0.0, index=rets.index, columns=rets.columns)
    for sleeve, w in bench_weights.items():
        W_bench[sleeve] = w
    bench = backtest(rets, W_bench, rf_ann, rebalance_flags(rets.index, BENCH_FREQ), start=inception)
    r_b = bench['ret'].dropna()
    rf_s = rf_daily.loc[r_s.index]
    r_eq = rets['equity'].loc[r_s.index]

    stats_s = perf_stats(r_s, rf_s, r_b)
    stats_b = perf_stats(r_b, rf_s)
    table = pd.DataFrame({'Strategy': stats_s, 'Benchmark': stats_b}).reindex(stats_s.index)
    table.loc['Beta vs MSCI World (EUR)'] = [
        (r_s - rf_s).cov(r_eq - rf_s) / (r_eq - rf_s).var(),
        (r_b - rf_s).cov(r_eq - rf_s) / (r_eq - rf_s).var()]
    table.loc['Average risk-free rate'] = [rf_s.mean() * 252] * 2

    years = len(r_s) / 252
    impl = {'Annual turnover (x NAV)': strat['turnover'].iloc[1:].sum() / years,
            'Transaction cost drag (p.a.)': strat['cost'].iloc[1:].sum() / years,
            'Average gross exposure': strat['gross'].mean(),
            'Average cash weight': strat['cash_w'].mean()}
    return {'inception': inception, 'strat': strat, 'bench': bench, 'r_s': r_s, 'r_b': r_b,
            'rf_s': rf_s, 'table': table, 'impl': impl}


# --- Table 4: performance by market regime (notebook cell c028) ----------------------
REGIMES = {'QE and low rates (2014-2015)': ('1900-01-01', '2015-12-31'),
           'Negative rates (2016-2021)': ('2016-01-01', '2021-12-31'),
           'Inflation shock (2022)': ('2022-01-01', '2022-12-31'),
           'Normalisation (2023-)': ('2023-01-01', '2100-12-31')}


def regime_stats(series, rf_s, min_days=20):
    """series: dict label -> daily returns. Same formulas as notebook Table 4."""
    rows = {}
    for name, (a, b) in REGIMES.items():
        for lab, r in series.items():
            rr = r.loc[a:b]
            if len(rr) < min_days:
                continue
            rf_ = rf_s.loc[rr.index]
            rows[(name, lab)] = {'CAGR': (1 + rr).prod() ** (252 / len(rr)) - 1,
                                 'Volatility': rr.std() * np.sqrt(252),
                                 'Sharpe': (rr - rf_).mean() / (rr - rf_).std() * np.sqrt(252),
                                 'Days': len(rr)}
    return pd.DataFrame(rows).T


# --- Section 9 (1): look-ahead test, as in the notebook -------------------------------
def lookahead_test(rets, rf_ann, inception, strategy_kw=None):
    """Alter every return after a cut-off date; the NAV up to that date must be unchanged."""
    strategy_kw = strategy_kw or {}
    nav = run_strategy(rets, rf_ann, start=inception, **strategy_kw)['nav']
    idx = nav.index
    cut = idx[len(idx) // 2]
    rets_mod = rets.copy()
    rets_mod.loc[rets_mod.index > cut] = rets_mod.loc[rets_mod.index > cut] * -3 + 0.01
    nav_mod = run_strategy(rets_mod, rf_ann, start=inception, **strategy_kw)['nav']
    return bool(np.allclose(nav_mod.loc[:cut], nav.loc[:cut])), cut


# --- New in the app: endowment with annual payouts (foundation view) ------------------
def payout_path(r, payout_rate, rule='real', inflation=0.02, start_value=10.0):
    """Endowment that pays out monthly at each month-end.
    r            daily portfolio returns (net), first day = first day after inception
    payout_rate  annual payout as a share of the initial endowment ('real') or of current value ('pct')
    rule         'real': fixed amount, indexed to inflation  |  'pct': payout_rate x current value
    inflation    constant annual inflation used for indexing and for real values
    Returns DataFrame with nominal value, real value and cumulative payouts (in the units of start_value)."""
    dates = r.index
    month_end = rebalance_flags(dates, 'M').values
    t0 = dates[0] - pd.Timedelta(days=1)
    yrs = ((dates - t0).days / 365.25).values
    defl = (1 + inflation) ** yrs
    R = r.values
    v = start_value
    value = np.empty(len(R)); paid = np.zeros(len(R))
    for i in range(len(R)):
        v = v * (1 + R[i])
        if month_end[i] and v > 0:
            p = (start_value * payout_rate / 12 * defl[i]) if rule == 'real' else v * payout_rate / 12
            p = min(p, v)
            v -= p
            paid[i] = p
        value[i] = v
    out = pd.DataFrame({'value': value, 'paid': paid, 'real_value': value / defl,
                        'real_paid': paid / defl}, index=dates)
    out['cum_paid'] = out['paid'].cumsum()
    out['cum_real_paid'] = out['real_paid'].cumsum()
    return out


def fmt_value(row, x):
    if pd.isna(x):
        return '–'
    return f'{x:.2%}' if row in PCT_ROWS else f'{x:.2f}'
