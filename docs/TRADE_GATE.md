# Trade Gate (advisory, v1, UNVALIDATED)

Screens every candidate play (Model Plays, Best Value, Pinnacle Edge) with independent checks, scores it 0-100, and shows why it
passes or is skipped. **Read-only: it never places, previews or changes an order.** Use it to *skip* plays, never to size up.

Why it exists: the closing-line benchmark in `research/r2` found that the live NBA/NCAAB models add no demonstrated information beyond
the closing line, and the paper ledger's CLV was mostly contaminated (see `clv_quality.py`). So a model's own "EV" does not earn a pass.
The heaviest check is whether the Polymarket price beats the SHARP (Pinnacle) fair price after fees.

| check | weight | what it measures |
|---|---:|---|
| sharp_edge | 35 | price vs sharp fair after net fee (hard block if not better) |
| model_agreement | 15 | model within a few points of sharp (0 at a 10-point gap) |
| liquidity | 15 | size at the best ask (hard block under $10) |
| spread | 10 | tight two-sided market |
| timing | 10 | inside the window where a valid close will exist (hard block < 30 min / started) |
| cost | 10 | net fee + half-spread |
| consensus | 5 | 3-LLM Model Arena agreement |

Pass = score >= 60, no hard block, and the play is **verifiable** (a sharp reference price and visible ask size are both required;
otherwise the score is capped at 59). Hard blocks also cover an existing position or open order on the same market. Unknown inputs get
neutral credit, never a bonus.

Validation: `gate_validation` scores each settled paper bet at its own snapshot time and compares passed vs skipped ROI with a
bootstrap interval. The gate stays **UNVALIDATED** until at least 100 settled bets would have passed *and* the passed-minus-skipped ROI
interval is above zero. Weights/threshold are reasoned from the research, not fitted to outcomes.

Data notes: Pinnacle-edge records carry no depth, so ask size is taken from the live order-book stream when the market is subscribed
(`top_ask_usd` for YES; `top_bid_qty * (1 - yes_bid)` for NO). Markets outside the stream stay "unverified".
