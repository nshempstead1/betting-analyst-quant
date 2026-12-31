# Longshot-"No" maker strategy: evidence and paper-test plan (draft, 2026-12-31)

_Written by Quant Builder. Analysis only; no orders placed and no live code changed._

## Question
Can Polymarket US longshot "No" selling (the favorite-longshot trade) be run profitably as a post-only maker strategy?

## Evidence so far
1. **Sportsbook closing lines, 2025 (n~9,200 games, moneyline, proportional de-vig).** Sides priced <=20% won 2-3 points less often than implied
   (0-5%: 3.5% implied vs 0.7% realized, n=288; 5-10%: 7.5% vs 5.5%; 10-15%: 12.5% vs 9.4%; 15-20%: 17.7% vs 15.2%).
   Favorites 85-100% won ~2-3 points more. Caveat: proportional de-vig overstates longshots; rerun with Shin/power de-vig. Not Polymarket data.
2. **Fees.** Taker gross fee ~0.0695*p*(1-p) per contract is ~6% of a 0.10 Yes but <1% of a 0.90 No. Maker (post-only) = $0 fee.
3. **Existing shadow maker (`pm_us_mm.py`, running since ~Dec 15; `data/mm/shadow_mm_ledger.jsonl`).**
   257 virtual quotes, 202 filled (78.6%), shadow P&L +$251.79 **all unrealized, 0 settled**, avg markout +2.2c,
   46 matched round trips with $135.15 locked. TWO_SIDED_SPREAD +$207 (market-neutral); DIRECTIONAL_MAKER +$44.
   **Hostile stress test = FAIL** (-$2,500 at 2x adverse markout, no rewards, -0.5c queue haircut). Avg queue wait ~504 min.
   Quotes <=0.15 are mostly YES bids (48 YES vs 7 NO), i.e. the shadow maker is currently *buying* longshots, not selling them.

## What is NOT known
Polymarket US longshot resolution frequencies for the markets actually traded (ties, overtime, first scorers, exact margin, props, futures).
Real fill rates and adverse selection for resting No bids. Whether the 78.6% simulated fill rate is realistic.

## Paper-test design (no real money)
- Universe: Yes price 3-15% on exact-margin bins, race-to-X, first scorer, 1H tie, overtime, props, futures. Exclude markets <60 min to start and live.
- Action: post-only resting **No** bids at (no_bid + 1 tick) only when no_ask - no_bid >= 2 ticks; size <= $50/market, <= $150/game, <= $500 total.
- Fill model: conservative queue-ahead + traded-through (existing `_check_conservative_maker_fill`), 2x adverse markout, no rewards.
- Log settlement: record resolution for every shadow fill; report P&L only on SETTLED fills.
- Cancel rules: toxicity >= 70, injury/lineup news, within 45 min of start.
- Report weekly: settled n, win rate vs implied by price bucket, net P&L after 0 fee, max drawdown, worst single-night loss.

## Go / no-go for any real capital (all must hold after >= 6 weeks and >= 300 settled fills)
1. Settled paper P&L > 0 under the hostile assumptions, not just base.
2. Realized No win rate exceeds price-implied by a margin larger than 2 standard errors in the 3-15% Yes bucket.
3. Worst night loss < 10% of the strategy's capital cap.
4. A human-approved, hard-capped design (spend caps, stop file), with Nick's explicit sign-off. No unattended live quoting by the agent.

## Immediate engineering tasks
- Add a settled-outcome join so `shadow_mm_ledger.jsonl` fills get graded (currently settled_quotes = 0).
- Add a `LONGSHOT_NO_MAKER` strategy flag to `pm_us_mm.py` per the design above (shadow only).
- Rerun the sportsbook calibration with Shin/power de-vig and by market type.
