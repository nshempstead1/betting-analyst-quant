# Corpus Prediction-Market Challenge: Draft Spec (illustrative)

_Draft by Quant Builder, 2026-12-24. Tier prices mirror a competitor's public listing and are placeholders, not recommendations. Not legal advice._

## Product
- User pays an entry fee and trades a **simulated** account against live Polymarket US prices.
- Pass = hit profit target before breaching loss limits. Reward = fixed cash payout (no profit split, no firm capital).
- One attempt per fee. Failure ends the attempt; fee is not refunded.

## Illustrative tiers and break-even pass rate

| Tier | Fee | Payout | Break-even pass rate | Margin/entry at 3% pass | at 5% | at 8% |
|---|---|---|---|---|---|---|
| Starter | $10 | $100 | 9.6% | $6.67 | $4.65 | $1.62 |
| Pro | $59 | $750 | 7.6% | $34.50 | $19.35 | $-3.37 |
| Elite | $109 | $1500 | 7.0% | $60.28 | $29.98 | $-15.47 |
| Max | $199 | $3000 | 6.4% | $102.13 | $41.53 | $-49.37 |

Assumptions: 3% card fees on entry, 1% payout-rail cost. Break-even = (fee x 0.97) / (payout x 1.01). Real pass rates depend entirely on target/loss-limit design and must be measured.

## Engine requirements (buildable standalone, read-only market data)
- Virtual balance, positions, mark-to-market on live bid/ask, settlement from market resolution.
- Depth-aware fills against the real order book with fees; reject fills larger than displayed depth. Thin books are the main farming risk.
- Rules: profit target, max total loss, max daily loss, min trade count, max position size, no opposite-side hedging on the same market (real-exposure rule), market allow-list, minimum price band.
- Scoring: P&L, drawdown, closing-line value, calibration (reuses the Edge CLV and Brier code).
- Audit log for every rule decision and fill; immutable, exportable for payout disputes.

## Not engineering, and blocking before launch
- **Legal:** paid skill contest with cash prizes on prediction-market outcomes: state gambling/contest/sweepstakes law, possible CFTC angle, money-transmission, terms of service. Needs counsel.
- **Data rights:** whether Polymarket's terms permit commercial redisplay of prices in a paid product.
- **Payments/KYC/tax:** payout rails, identity checks, 1099 handling, chargebacks, multi-account fraud.
- **Support/reputation:** clear rule text, documented payout SLA; this category draws payout-complaint reviews.

## Suggested build order
1. Standalone simulator + rules engine with tests (no Corpus HQ dependency).
2. Backtest the rules on historical order books to estimate pass rates per target/loss setting.
3. Tune tiers so the break-even pass rate sits well above the measured pass rate.
4. Legal review, then private beta, then integrate into Corpus HQ by whoever owns that system.
