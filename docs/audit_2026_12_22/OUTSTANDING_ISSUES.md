# Outstanding Issues, Unverified Items & Recommended Next Steps
**Generated (UTC):** `2026-12-22T18:47:33Z`

## What Remains Unverified (Data / Infrastructure Blockers)
1. **Historical Pinnacle & Circa Odds:** No timestamped multi-horizon (`T-24h`, `T-6h`, `T-1h`, `T-15m`, `T-5m`, close) sharp book database exists on server; The Odds API free tier is exhausted (`0` credits).
2. **Historical ESPN FPI / BPI & Point-in-Time KenPom Archives:** Unavailable historically; cannot verify any historical edge vs ESPN or historical KenPom.
3. **Historical Pre-Game Injury & Goalie Confirmation Timestamps:** NBA official injury PDFs, NHL confirmed starting goalies, and NFL late inactives are available prospectively (Dec 2026+) but NOT historically with exact announcement timestamps.
4. **Verified Live Exchange Fill Receipts:** Zero historical live Polymarket execution receipts exist for backtested seasons, so all historical maker profitability remains hypothetical/simulated.
5. **True Untouched Prospective Holdout:** All historical datasets through Dec 21, 2026 have been repeatedly inspected during prior model iterations; a genuine forward-testing period starts ONLY after locking the fixed Phase 8 pipeline.

## Recommended Priority Roadmap
1. **Freeze & Run Prospective Forward Test (No Real-Money Scaling Yet):** Merge the Phase 2/8/9 fixes after review and accumulate >=500 strictly pregame, 3/3-provider forward-test games with genuine T-5m pregame CLV capture.
2. **Retire Duplicate JSON Config Clones:** Replace the duplicate `ConfigurableEnsemble` configs in `/opt/quant-lab-v2/workspaces/{claude,openai,gemini}` with the differentiated Phase 4 architectures.
3. **Shift Alpha Research to Market-Anchored Microstructure & Pregame News Speed:** Pure box-score models trail closing lines across all 5 sports. Sustainable edge requires anchoring to live consensus odds and pricing genuinely orthogonal pregame information (confirmed backup goalies, late injury scratches, bowl opt-outs, weather shocks, and passive queue-position market making with strict adverse-selection controls).
