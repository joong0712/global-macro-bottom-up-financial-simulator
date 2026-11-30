# V26 indicator discovery — exploratory protocol
No results yet. No 2023–2026 inputs, downloads or labels. Warmup 2017–2018 only; signals 2019–2022, labels must end within their respective 2019–20 or 2021–22 block. Reject forbidden years before reading files and after parsing. No trading, spending, or main merge.
## Data
Reuse pinned marcap and v24 point-in-time universe; adjustment ratios are provisional, not official corporate-action certification. Use dimensionless returns and within-window ratios only; no absolute backward-adjusted price levels as features. Missing/suspended sessions are not zero returns. Report missingness and delisting censoring; do not infer investability from surviving labels.
## Fixed candidates
Let r be daily log adjusted close return, q raw traded amount, m equal-weight eligible market return. All windows end at signal close. Primary n=20, secondary n=5,10,60. Undefined denominator or incomplete window => NaN.
- K01 signed efficiency: sum(r)/sum(abs(r)). Known signed Kaufman-like baseline, not a novelty claim.
- K02 directional liquidity response: sum(r+)/sum(q on positive days) minus sum(abs(r-) )/sum(q on negative days), multiplied by mean(q). Both signs required.
- K03 downside resistance: mean(r-m conditional on m<0), at least 5 down-market observations.
- K04 asymmetric compression: log((mean of squared positive returns in recent n / corresponding preceding n)/(mean of squared negative returns in recent n / corresponding preceding n)); zero denominators or numerators => missing. Positive implies relative downside compression, not necessarily bullish.
- K05 recovery: mean(r_t conditional on r_(t-1)<0)/mean(abs(r_(t-1)) conditional on r_(t-1)<0), at least 5 observations.
- K06 cohesion: mean of signed efficiency over windows n, 2n, 3n; complete windows required.
These are exploratory candidate definitions, not claimed inventions. Literature and equivalence audit required.
## Parallel tracks
A: daily cross-sectional Spearman correlation of existing 188 features, pairwise coverage, median across dates; cluster at absolute correlation 0.9 (complete linkage). Report actual feature count and missingness.
B: compare pre-signal features across next-open to H-session-close return bins <=-5%, >=+5%, and middle; report censoring and both tails, not just winners.
C: candidate rank IC, daily deciles, top-minus-bottom spread and downside frequency; primary H=10, secondary H=1,3,5,20. Next-open execution proxy, no claim of fills. Use common eligible observations for baseline comparisons.
D: incremental daily rank regression against momentum, volatility, liquidity and existing indicator representatives; representatives chosen by coverage then lexical name, not outcome. Report residual IC and comparison with K01.
## Gates
Primary family six candidates at n=20 H=10. Positive mean daily IC in both blocks; one-sided 20-session block bootstrap (5000 draws, seed 20261130), Holm across six using max of block p-values. Require adjusted p<0.05 and positive residual IC in both blocks to nominate for portfolio testing. Secondary 114 combinations descriptive only; no tuning or promotion from secondary results. Daily minimum 100 paired eligible observations; report coverage and effective days. No independent evidence from reused years. Portfolio test requires separate protocol; no holdout access without explicit approval and frozen single model/data contract.
Only aggregate results committed; raw per-security rows stay private. No paid compute or automatic workflow added.
