# V430: KIS minute pilot
No proprietary K-SWING model, no live orders. V429 four public-inspired intraday approximations. Start with Nov 2–26 2026, prior-day top30 by trailing20 average turnover from historical common-share universe; expand only with actual data. Continuous KRX session 09:00–15:19, 76 five-minute bars. Closing auction is checked against daily data but excluded from signals. Exit at 15:15 open, last new signal at 15:05, intraday SMAs reset each day. No fabricated bars. Special-hour and missing-bar days excluded with coverage report; if any stock fails, entire date is excluded. Exact daily close/volume reconciliation against pinned Marcap; corporate actions, sparse bars and non-KRX source mismatches can reduce coverage. Results with missing days are diagnostic, not representative. Five-minute fill proxies, not order-book execution. Same-bar stop-first; 24 combinations. 
Official KIS API FHKST03010230: https://github.com/koreainvestment/open-trading-api/blob/main/examples_llm/domestic_stock/inquire_time_dailychartprice/inquire_time_dailychartprice.py
Session structure/pagination independent report: https://wikidocs.net/453548
Use local terminal only, do not paste API credentials into chat or commit them. Install pandas numpy pyarrow requests and project dependencies. Put pinned Marcap files into a private directory:
- 2024: https://raw.githubusercontent.com/FinanceData/marcap/94c138df4bf7376be8d28f979edb14020e2a547a/data/marcap-2024.parquet
- 2025,2026: https://raw.githubusercontent.com/FinanceData/marcap/ad832658580379c20b8f605797afb10ecfcc690f/data/marcap-2025.parquet and marcap-2026.parquet.
Export KIS_APP_KEY and KIS_APP_SECRET privately, optionally KIS_ACCESS_TOKEN for an already authorized session. Run:
```sh
python -m research.k_swing.discovery_v26.kis_collect_v430 --daily /path/to/daily --cache /path/to/private/minute-cache --out /path/to/private/results --mode paper
```
Use real only with real API keys; read-only quotations and token issuance, no order methods. Do not publish licensed raw data. Share aggregate report.json if desired. No API access in chat or validated live source response yet.
