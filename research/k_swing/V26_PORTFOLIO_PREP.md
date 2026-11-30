# V26 portfolio preparation (not authorization to run)
No market portfolio experiment until the original raw IC and residual IC gates pass. No 2023–2026 data, no orders, paid runner or main merge. This branch only prepares execution mechanics.
## Proposed fixed diagnostic
K02 n=20 H=10, long-only top 20 eligible names, next open, 10 overlapping cash sleeves, same 2019–20 and 2021–22 blocks. Compare K01, cash and equal-weight eligible benchmark; no optimized thresholds. Full separate protocol and decision criteria must be frozen after the residual gate and before any portfolio results.
## Execution corrections
Use forward-only price adjustment factor; no future last-observation lookup. Missing or halted positions remain assets, not cash; blocked exits retried only on observable tradable non-limit-down days. Do not assume an executable liquidation at block end. Report terminal marked NAV, cash-only zero-recovery stress and unresolved marked value separately. Limit-band and close/open proxies are imperfect: OHLCV cannot establish auction queue position or exact fills. Raw volume, official corporate actions and delisting recovery remain uncertified. Cash-only is a stress scenario, not a claim of zero recovery. Daily marked returns may understate risk of stale prices; report this limitation. No portfolio output from this preparation.
## Synthetic checks
Halted unresolved position, delayed observable exit, future disappearance/adjustment prefix invariance, limit-up blocked entry, cross-block rejection. Test execution still required.
