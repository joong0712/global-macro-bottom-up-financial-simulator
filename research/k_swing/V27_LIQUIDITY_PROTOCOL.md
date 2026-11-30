# V27 liquidity discovery (development-only; frozen before new candidate results)
V26 K02 failed all three development blocks including 2023–24 (net CAGR -23.10%, gross -9.82%, excess -17.88% annualized). No rescue or change to prior verdict. New candidate hypotheses are exploratory on already inspected 2019–24.
Sources (conceptual inspiration, not replicated findings):
- Amihud (2002), https://doi.org/10.1016/S1386-4181(01)00024-6
- Barardehi et al. (2021), https://doi.org/10.1093/rapstu/raaa022
- Korea liquidity shocks, https://doi.org/10.1111/ajfs.12360
- Chordia et al. order imbalance, https://www.sciencedirect.com/science/article/pii/S0304405X02001368
- Novy-Marx & Velikov (2016), https://www.nber.org/papers/w20721
- Qlib and Alphalens: https://github.com/microsoft/qlib ; https://github.com/quantopian/alphalens ; methodology only, no borrowed code.
Inputs: causal adjusted open/close, raw traded amount q>0, traded mask, exact pinned 2017–24 files; no 2025/26. r=log(close/open) (same-day), market=equal-weight eligible log intraday return. Missing or halted sessions not zero-filled. Full 20-day windows except explicit 60-day warmup. All denominators strictly positive; undefined NaN. Scores higher = buy, no sign flipping.
L01: [sum(r+)/sum(q on up days) - sum(|r-|)/sum(q on down days)] * mean(q) over 20 days. Intraday K02.
L02: (A_up-A_down)/(A_up+A_down), A_side=mean(|r|/q conditional on sign), at least 5 observations each side within complete 20-day window. Bounded directional impact asymmetry, not actual signed order flow.
L03: log(previous 20-day mean(abs(r)/q) / current 20-day mean(abs(r)/q)). Positive = falling illiquidity (proxy only).
L04: L01 times positive-clipped cross-sectional percentile of L03 (percentile 0..1 among eligible on that day); liquidity improvement weighting. No fitted weights.
Comparators: frozen K02 and K01 n20. Fixed horizon H10, next open to Hth close; no cross-block labels. Primary descriptive daily rank IC, ICIR, top10% gross returns/downside, estimated roundtrip-cost-adjusted returns using signal-date turnover and date-specific scheduled tax, rank persistence, top20 membership turnover. Four new hypotheses, 3 block intersection one-sided 20-session circular bootstrap p-values Holm adjusted across four; positive IC all blocks and adjusted p<.05, not confirmation. Report all candidates and run identical causal top20 H10 portfolios in each of 3 blocks (net, gross, doubled fee/slippage) even if IC fails. No promotion unless raw IC gate AND all three existing economic gates pass. Residual tests and separate freeze required before validation. Portfolio outcomes not used to retune this version. No independent validation claim. 2025 retrospective and 2026 final remain sealed. Banding is a future separate execution-policy study; do not alter H10 mechanics in this test. No paid runners or live trades.
