# Hanseatic All-Weather Strategy – interactive backtest

Optional application for the **2270 Financial Modeling** group assignment (Nova SBE).
Elbtor Asset Management is a fictional asset manager; this is not investment advice.

**Live app:** `https://<your-app>.streamlit.app` · **Notebook:** `2270_FM_Elbtor_AllWeather_v5.ipynb`

## What the app does

The strategy is an unlevered inverse-volatility (risk-parity) portfolio of
iShares Core MSCI World (EUNL), iShares eb.rexx Government Germany 2.5–5.5yr (EXHC) and
Xetra-Gold (4GLD), rebalanced monthly and compared with a 30/70 euro benchmark.

In the sidebar you can change the main assumptions and immediately see the effect on the
cumulative performance against the benchmark (both start at 1), the performance table
(annualized return, volatility, Sharpe ratio, alpha, beta, information ratio, max drawdown),
weights and risk shares, drawdowns, calendar-year returns, costs and attribution:

| Assumption | Base case |
|---|---|
| Volatility window | 60 trading days |
| Rebalancing | monthly |
| Execution | same close (lag 1) |
| Gold in the portfolio | yes |
| Bund sleeve | 2.5–5.5y |
| Transaction costs | 5 bp |
| Volatility target / leverage | off |
| Benchmark equity share | 30% |
| Evaluation period | Feb 2014 – Oct 2026 |

Every chart is also compared with the prospectus base case, and *Reset* restores it.

Three tabs go beyond the parameter sliders:

- **Foundation payout** – choose an endowment, an annual payout (fixed and inflation-indexed, or a % of
  current value) and an inflation rate, and see whether the strategy and the benchmark would have
  preserved the real value of the capital, and how deep the setbacks were.
- **Market regimes** – CAGR, volatility and Sharpe ratio in the four regimes of prospectus Table 4
  (QE, negative rates, 2022, normalisation) for the current settings.
- **✓ Notebook check** – recomputes the base case over the full sample and compares all figures
  with prospectus Table 2 (✓ / ≈ / ✗), and runs the notebook's look-ahead test.

## Consistency with the notebook

`engine.py` contains `target_weights`, `rebalance_flags`, `backtest`, `run_strategy` and
`perf_stats` copied unchanged from the notebook, together with the same data cleaning and
total-return construction. With the default settings the app reproduces Table 2 of the
prospectus (CAGR 2.63%, volatility 3.35%, Sharpe 0.60, max drawdown 8.9%). The *Notebook check*
tab verifies this live; the reference values sit in the `PROSPECTUS` dictionary at the top of `app.py`
and must be updated if the prospectus changes.

## Data

Daily prices and distributions come from Yahoo Finance (`yfinance`), and the ECB deposit facility rate
comes from FRED (`ECBDFR`). Both are downloaded at start-up and cached for 24 hours. If Yahoo
is unavailable, the app falls back to the last saved snapshot in `data/` (optional, see below).

## Run locally

```bash
git clone https://github.com/ameliepressl/elbtor-allweather-app.git
cd elbtor-allweather-app
pip install -r requirements.txt
streamlit run app.py
```

Optional fallback snapshot (recommended before the grading period, because Yahoo sometimes
rate-limits shared cloud servers):

```bash
python make_snapshot.py      # writes data/close.csv, data/divs.csv, data/rf.csv
git add data && git commit -m "Add data snapshot" && git push
```

## Deploy on Streamlit Community Cloud

1. Push this folder to a **public** GitHub repository, so graders can open it.
2. Go to share.streamlit.io, sign in with GitHub, click **Create app**.
3. Choose the repository, branch `main`, main file `app.py`, then **Deploy**.
4. Put the app URL and the repository URL in the prospectus, the notebook and `GITHUB_URL` at the top of `app.py`.

## Files

| File | Purpose |
|---|---|
| `app.py` | Streamlit interface |
| `engine.py` | Data, strategy and performance calculations (from the notebook) |
| `make_snapshot.py` | Optional data snapshot for the API fallback |
| `requirements.txt` | Python dependencies |
| `.streamlit/config.toml` | Colours of the app |

## AI disclosure

The app code was written with AI coding assistance (Claude, Anthropic). The group checked that the
base case reproduces the notebook's numbers and reviewed the code.
