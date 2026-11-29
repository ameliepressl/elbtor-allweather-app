"""Optional: save the API data to data/*.csv so the deployed app still works if Yahoo Finance
rate-limits Streamlit Cloud. The app always tries the live API first and uses the snapshot only
as a fallback. Run locally:  python make_snapshot.py  and commit the data/ folder."""
from pathlib import Path

import engine as E

out = Path(__file__).parent / 'data'
out.mkdir(exist_ok=True)
close, divs, rf = E.download_raw()
close.to_csv(out / 'close.csv')
divs.to_csv(out / 'divs.csv')
rf.to_frame('rf').to_csv(out / 'rf.csv')
print(f'Saved {close.shape[0]} days x {close.shape[1]} tickers and {len(rf)} rate observations to {out}/')
