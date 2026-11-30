# V28 indicator-first literature survey — 2026-11-30
Research notes, not preregistered experiments. Sources reviewed via publisher abstracts, official pages and project documentation. Not a claim of full-paper replication or novelty. Previous K01–K06/L01–L04 results are exploratory; no new market inputs or experiments. Keep 2025/26 sealed and avoid designing from publications reporting those test years. Use 2017–18 warmup, 2019–24 development blocks.
## Parallel tracks
A Korea short reversal/volume shocks:
- https://www.kci.go.kr/kciportal/landing/article.kci?arti_id=ART002987582 : high-turnover short momentum not supported in Korea; stronger reversal among small illiquid names.
- https://www.kci.go.kr/kciportal/landing/article.kci?arti_id=ART003155777 : monthly volume shocks negatively related to subsequent returns; not evidence of a 10-day signal.
- https://doi.org/10.1111/ajfs.12360 : Korean liquidity shock continuation short-lived.
B price path:
- https://doi.org/10.1093/rfs/hhu003 : information discreteness and momentum; original horizons differ.
- https://www.nber.org/papers/w14804 ; https://www.kci.go.kr/kciportal/ci/sereArticleSearch/ciSereArtiView.kci?sereArticleSearchBean.artiId=ART001879228 : MAX effect and Korean evidence.
C overnight/intraday:
- https://www.sciencedirect.com/science/article/pii/S0304405X19300650 ; https://www.sciencedirect.com/science/article/pii/S1544612323001526 ; https://doi.org/10.1111/j.2041-6156.2011.01042.x : return decomposition, Korean reactions. Do not confuse same-day reversal with next-open H10 profitability.
D residual:
- https://doi.org/10.1016/j.jempfin.2011.01.003 : residual momentum; market-only residual is not reproduction of multi-factor model.
E microstructure/risk:
- https://doi.org/10.1111/j.1540-6261.2012.01729.x ; https://doi.org/10.1093/rfs/hhx084 : daily-price spread proxies; actual quotes/auction fills unavailable.
- https://www.cambridge.org/core/journals/journal-of-financial-and-quantitative-analysis/article/abs/good-volatility-bad-volatility-and-the-cross-section-of-stock-returns/B9203F87AB93D8DEAD51CB692587350E ; https://www.sciencedirect.com/science/article/pii/S0304405X21002506 : signed variance and semibetas; daily approximation is not intraday realized variation.
F investor flow:
- https://www.kci.go.kr/kciportal/ci/sereArticleSearch/ciSereArtiView.kci?sereArticleSearchBean.artiId=ART001883811 ; https://data.krx.co.kr/ ; https://github.com/sharebook-kr/pykrx : investigate historical foreign/institution/retail net buy and timestamp availability; actual API access/coverage not established. Do not treat investor-level net flow as aggressive order imbalance.
G nonlinear and symbolic:
- https://doi.org/10.1093/rfs/hhaa009 : nonlinear interactions of liquidity, trends and volatility.
- https://arxiv.org/abs/1601.00991 : formulaic alpha reference; use as comparison only.
- https://github.com/microsoft/qlib ; https://github.com/ICT-FinD-Lab/alphagen ; https://github.com/MilesCranmer/PySR ; https://www.openassetpricing.com/ : methodology/reference libraries, no copied code or installations.
H multiple testing:
- https://www.nber.org/papers/w20592 : factor zoo multiple testing; record all search trials, not only winners.
## Candidate ideas for next preregistration (not validated, not final)
Use causal adjusted prices, full trailing windows and nonzero denominators, raw traded amount, missing halted sessions. For price paths r = log(C_t/C_{t-1}), g = log(O_t/C_{t-1}), d = log(C_t/O_t); ranks are cross-sectional on eligible names only, 0..1. All formulas are proposals; record baselines to test incremental information.
P01 continuous path: sum(r) * (1 - sum(r^2)/sum(abs(r))^2), n20; compare cumulative return, K01, concentration separately.
P02 shock absorption: -mean(r * max(log(q/median(q_{t-20:t-1})),0)) over last 5 days; compare reversal and volume shock separately; sign is a reversal hypothesis.
P03 gap correction: -mean(g * max(0,-sign(g)*d)/(abs(g)+abs(d))) over 20 days; zero denominator missing; use lagged gap correction, not same-day trade.
P04 market residual reversal: -sum(e)/sqrt(sum(e^2)) over last 5 days; e_t = r_t - alpha_{t-1} - beta_{t-1}*m_t, rolling 60-day fit through t-1; compare market-adjusted return and reversal.
P05 downside-resilient elasticity: rank(K02) * (1-rank(sum(min(e,0)^2)/sum(e^2))) over 20 days; compare both components and K02; risk component assessed separately.
P06 robust price impact: median(r/q | r>0) - median(abs(r)/q | r<0), times median(q), n20, min5 each, full valid window; intraday returns; compare L01/L02 and K02.
P07 investor pressure differential: rank(rolling 5d foreign net buy / total traded value) - rank(rolling 5d retail net buy / total traded value); conditional on verified data coverage/timestamps; not computable with current OHLCV alone.
P08 symbolic search: bounded grammar (+,-,*,safe divide, rank, lagged rolling aggregates), fixed complexity and trial cap before running; CPU-first; time-ordered training with purged H10 labels; compare ridge and shallow tree; no 2025/26 use. Not an automatic profitability guarantee.
## Next steps
Audit existing 188 feature definitions before implementation; compare algebraic overlap, rank corr and residual IC. Separate risk forecasts from return predictions. Fixed primary H10 and predefine all test directions, evaluation blocks and Holm family, cost-adjusted outcome, turnover and full portfolio gate before running. Count failed experiments. New hypotheses are development-only, no reversal of V27 NO_GO or premature holdout release. 
