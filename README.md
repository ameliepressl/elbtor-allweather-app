# Elbtor All-Weather Reserve – interactive backtest

Optional application for the **2270 Financial Modeling** group assignment (Nova SBE).
Elbtor Asset Management is a fictional asset manager; this is not investment advice.

**Live app:** https://elbtor-allweather.streamlit.app · **Notebook:** `2270_FM_Elbtor_AllWeather_vFINAL.ipynb`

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
| Trade execution | closing auction on the last trading day, signal from the previous close |
| Gold in the portfolio | yes |
| Bund sleeve | 2.5–5.5y |
| Transaction costs | 5 bp, incl. first purchase, for strategy and 30/70 |
| Xetra-Gold custody fee | not deducted (can be switched on: 0.30% p.a.) |
| Management fee | 0 (prospectus illustrates 0.30%) |
| Volatility target / leverage | off |
| 30/70 equity share | 30% |
| Evaluation period | Nov 2016 – Oct 2026 (headline); data allow Feb 2014 |

Tabs:

- **Performance table** – notebook Table 2 for strategy, 30/70 and cash, with interpretation and risk class.
- **3-year holding periods** – notebook Figure 5 / Table 2c: how often a holding period of 1–5 years
  made money and beat cash, in the selected window (prospectus: ten years).
- **Periods & regimes** – notebook Table 2b (3, 5, 10 years, full period) and Table 4 (market regimes).
- **Allocation, Risk, Calendar years, Costs & attribution** – notebook Sections 6 and 7.
- **✓ Notebook check** – recomputes the base case with the notebook's settings and compares 44 figures printed in
  the final prospectus (✓ / ≈ / ✗); runs the notebook's look-ahead tests (1a, 1b).

Every result is also compared with the prospectus base case, and *Reset* restores it.

## Consistency with the notebook

`engine.py` contains `target_weights`, `rebalance_flags`, `backtest`, `run_strategy` and `perf_stats`
copied unchanged from notebook vFINAL, together with its data cleaning, total-return construction, inception
rule (`EVAL_START = 2016-10-31`), signal timing (`SIGNAL_LAG = 1`), holding-period, period, regime and risk-class
calculations. Run on the same data, the notebook and the app give identical results. The reference values for the
*Notebook check* sit in the `PROSPECTUS` dictionary at the top of `app.py` and must be updated if the prospectus changes.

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

## Use of generative AI

We used ChatGPT and Claude as supporting tools in this project. They helped us develop parts of our code and refine the design of the prospectus. The group itself decided on the investment strategy and its parameters. We checked the AI-supported code by running the notebook end to end in Google Colab and testing its results. We take full responsibility for the code, the strategy and the conclusions, and can explain and justify each of them.
