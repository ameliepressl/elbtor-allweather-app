# Elbtor All-Weather Reserve – interactive backtest

Optional application for the **2270 Financial Modeling** group assignment (Nova SBE).
Elbtor Asset Management is a fictional asset manager; this is not investment advice.

**Live app:** https://elbtor-allweather.streamlit.app · **Notebook:** `2270_FM_Elbtor_AllWeather_v7.ipynb`

## What the app does

The All-Weather Reserve is an unlevered inverse-volatility (risk-parity) portfolio of
iShares Core MSCI World (EUNL), iShares eb.rexx Government Germany 2.5–5.5yr (EXHC) and
Xetra-Gold (4GLD), rebalanced monthly. It is meant for strategic reserves (Mittelstand companies,
entrepreneurial families, foundations) and is compared with **cash at the ECB deposit rate** and a
**30/70 portfolio**, as in the notebook and the prospectus.

In the sidebar you can change the main assumptions and immediately see the effect on every chart and table:

| Assumption | Base case |
|---|---|
| Volatility window | 60 trading days |
| Rebalancing | monthly |
| Trade execution | same-day close (lag 1) |
| Gold in the portfolio | yes |
| Bund sleeve | 2.5–5.5y |
| Transaction costs | 5 bp |
| Management fee | 0 (prospectus illustrates 0.30%) |
| Volatility target / leverage | off |
| 30/70 equity share | 30% |
| Evaluation period | Nov 2016 – Oct 2026 (headline); data allow Feb 2014 |

Tabs:

- **Performance table** – notebook Table 2 for strategy, 30/70 and cash, with interpretation and risk class.
- **3-year holding periods** – notebook Figure 7 / Table 2c: how often a holding period of 1–5 years
  made money and beat cash, since February 2014.
- **Periods & regimes** – notebook Table 2b (3, 5, 10 years, full period) and Table 4 (market regimes).
- **Allocation, Risk, Calendar years, Costs & attribution** – notebook Sections 6 and 7.
- **✓ Notebook check** – recomputes the base case with the notebook's settings and compares all figures of
  prospectus Table 2 and Table 2c (✓ / ≈ / ✗); runs the notebook's look-ahead test.

Every result is also compared with the prospectus base case, and *Reset* restores it.

## Consistency with the notebook

`engine.py` contains `target_weights`, `rebalance_flags`, `backtest`, `run_strategy` and `perf_stats`
copied unchanged from notebook v7, together with its data cleaning, total-return construction, inception
rule (`EVAL_START = 2016-10-31`), holding-period, period, regime and risk-class calculations.
The reference values for the *Notebook check* sit in `PROSPECTUS_T2` and `PROSPECTUS_T2C` at the top of
`app.py` and must be updated if the prospectus changes.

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

Optional fallback snapshot (recommended before grading, because Yahoo sometimes rate-limits shared
cloud servers):

```bash
python make_snapshot.py      # writes data/close.csv, data/divs.csv, data/rf.csv
git add data && git commit -m "Add data snapshot" && git push
```

## Deploy on Streamlit Community Cloud

1. The repository must be **public**, so graders can open it.
2. share.streamlit.io → **Create app** → repository `ameliepressl/elbtor-allweather-app`, branch `main`,
   main file `app.py` → **Deploy**. Pushes to `main` redeploy the app automatically.

## Files

| File | Purpose |
|---|---|
| `app.py` | Streamlit interface and prospectus reference values |
| `engine.py` | Data, strategy and performance calculations (from the notebook) |
| `make_snapshot.py` | Optional data snapshot for the API fallback |
| `requirements.txt` | Python dependencies |
| `.streamlit/config.toml` | Colours of the app |

## AI disclosure

The app code was written with AI coding assistance (Claude, Anthropic). The group checked that the
base case reproduces the notebook's numbers (Notebook check tab) and reviewed the code.
