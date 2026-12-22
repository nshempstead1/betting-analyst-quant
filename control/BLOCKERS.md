# Active Blockers & Data Gaps

**Last Updated (UTC):** `2026-12-22T18:50:00Z`

| ID | Blocker | Severity | Impact | Workaround / Resolution Path |
|---|---|---|---|---|
| **BLK-001** | **The Odds API credits exhausted (`0` remaining)** | High | No live or historical Pinnacle / Circa timestamped odds feed | Prospective collector uses free public ESPN multi-book odds + Polymarket public L2/trades until Nick approves paid Odds API renewal. Historical Pinnacle/Circa remain `UNAVAILABLE`. |
| **BLK-002** | **No historical point-in-time KenPom archive** | Medium | Cannot include historical KenPom in walk-forward NCAAB backtests without look-ahead bias | Live daily KenPom API snapshots are archived prospectively with timestamps going forward; historical KenPom benchmark stays `UNAVAILABLE`. |
| **BLK-003** | **No historical timestamped NBA injury / NHL goalie / NFL inactive feeds** | High | Historical backtests rely on lagged box-score/schedule features only; cannot test injury/goalie alpha historically | Isolated prospective collector (`/opt/quant-lab-v2/prospective_holdout/`) now captures timestamped NBA/NFL/NHL/College pregame availability feeds starting `2026-12-22`. |
| **BLK-004** | **No verified historical live exchange fill receipts** | High | Cannot prove real-money execution edge historically | All historical ROI tables explicitly labeled as `HISTORICAL_SPORTSBOOK_PRICE_SIMULATION` or `HISTORICAL_EXCHANGE_ORDERBOOK_REPLAY`; verified live fills labeled `UNAVAILABLE`. |
| **BLK-005** | **No historical Kalshi or ESPN FPI/BPI timestamped archive** | Low | Benchmarks unavailable for historical comparison | Explicitly marked `UNAVAILABLE` in all manifests and reports (never fabricated). |
| **BLK-006** | **All historical datasets through `2026-12-21` previously inspected** | Medium | Cannot be claimed as an untouched holdout | Fresh prospective holdout begins `2026-12-22T18:50Z` under OS-level `chmod 700 root:root` protection. |
