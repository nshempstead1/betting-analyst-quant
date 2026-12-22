# Development data inventory
Round 3 private frozen development files end on 2026-12-14 or earlier. Dates and SHA-256 in the registry. NFL 1,901 games from 2020, NBA 5,304 from 2022, NHL 5,763 from 2022, NCAAB 13,471 from 2024, NCAAF 4,562 from 2022. These dates were used in previous research. Folds and scores come from the frozen development copy. The audit market snapshots have opening and closing references by team, date and game ID, without certified publication times. NFL has only closing prices. Do not infer an opening from them.

The separate public Kalshi minute archive uses away-oriented YES-equivalent bid and ask closes at T−60 through T−65 minutes relative to the archived UTC scheduled start. Home midpoint is one minus their mean. Spread and total snapshots have their own timestamps. Bars lack certified first observation, quote depth and fills. No live bestAsk or bestBid checked. No execution estimate. All study submissions are HISTORICALLY_RECONSTRUCTED.

| Source | Inputs and limitations |
|---|---|
| [Official NHL club schedule example](https://api-web.nhle.com/v1/club-schedule-season/ANA/20232024) | New public cross-check, four completed seasons 2022–25. All 5,228 games matched by ID, date and score, including 372 shootout corrections. No new seasons or reserved outcomes. Final records may be revised. Historical data retained privately. |
| [MoneyPuck](https://www.moneypuck.com/data.htm) | Prior private team xG, five-on-five and high-danger summaries. Shot models can be revised. Check usage terms and attribution before external distribution. Existing NHL goalie game records supply lagged start frequencies, never a current starter. |
| [nflverse update schedule](https://nflreadr.nflverse.com/articles/nflverse_data_schedule.html) and [nflfastR](https://github.com/nflverse/nflfastR) | Existing postgame play-by-play summaries, passing, CPOE and EPA. Retrospective corrections possible. Need timestamped QB/pressure, drive and injury snapshots. Roster and depth chart publication cadence may differ. |
| [hoopR](https://github.com/sportsdataverse/hoopR) | Potential possession reconstruction from events. Validate substitutions against minutes before using lineup interactions. Public code licensing does not confer source redistribution rights. Existing team pace and NCAAB shooting summaries are lagged only. |
| [CollegeFootballData](https://collegefootballdata.com/api-tiers) | Candidate PPA, talent, transfers, returning production and coaching metadata. API tier, key and vintage requirements unresolved. No new subscription. |
| [Open-Meteo](https://github.com/open-meteo/open-meteo) | Require issued forecasts for weather and verified schedule/venue coordinates for travel. Observed weather or a revised schedule would leak. Free access has use restrictions. |
| [Historical odds](https://the-odds-api.com/historical-odds-data/) | Paid historical endpoint excluded. Need archived opening observation clocks and both-side prices. Existing team reports cannot identify first injury publication. |

No raw data is published. Free public access does not establish reuse rights. Prior summaries have unknown vintage and cannot meet the prospective tier.
