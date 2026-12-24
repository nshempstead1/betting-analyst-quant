# Public input preparation

Use a new local directory for INPUT. Source links and transformations are pinned in each adapter. Keep the original provider data and normalized rows local. [manifest.json](manifest.json) records software versions and SHA-256 digests for the nine model inputs. The row counts include multiple snapshots of the same games.

## Sources

- [nflverse/nfldata](https://github.com/nflverse/nfldata/blob/ca6c26561f246f288a75b605a2fed4f163b8d78c/data/games.csv) supplies historical schedules, results and undated prices. The adapter converts the projected home margin into the home team's handicap.
- [minmaxxxer, Pinnacle Historical Odds](https://github.com/minmaxxxer/pinnacle-historical-odds/blob/b258978927f8bab0b6b6b2998f27a33f0b4c50c0/data/pinnacle_closing_odds_2024_25.csv), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The pro adapter selects the NBA and NHL, preserves quoted decimal prices and separates opening and closing snapshots.
- [NocturneBear NBA data](https://github.com/NocturneBear/NBA-Data-2010-2024/tree/a5f108b5b1f08074d78b9e8e901926a9ce4c06c5) supplies the two team totals CSVs listed in prepare_nba_history.py.
- [SportsDataverse](https://sportsdataverse.org), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The adapters select finals, normalize dates, resolve team names and attach available handicaps. Place Parquet files in INPUT as nba_schedule_YYYY.parquet (2025–26), nhl_schedule_YYYY.parquet (2015–26), mbb_schedule_YYYY.parquet (2016–26), cfb_schedule_YYYY.parquet (2016–25) and betting_YYYY.parquet (2023–25). The source directories are [hoopR NBA](https://github.com/sportsdataverse/hoopR-nba-data/tree/82b5cf01bff6820a4e71b7b3dda627d385c613a1/nba/schedules/parquet), [fastRhockey](https://github.com/sportsdataverse/fastRhockey-nhl-raw/tree/7daefd019f601f57dfb2716e84c458d84034df5d/nhl/schedules/parquet), [hoopR MBB](https://github.com/sportsdataverse/hoopR-mbb-data/tree/c129f3869f912cdc1e86b8ee7f68c5c6b109e1f7/mbb/schedules/parquet) and [cfbfastR](https://github.com/sportsdataverse/cfbfastR-cfb-data/tree/124782b997360604fd6130e9687f4a9a8130bf95/cfb).
- [CFBD lines archived by gavker06](https://github.com/gavker06/cfb-forecast/tree/f83b93ceda2b9ef7aa3e1701331f6b083c882d7b/data) supply 2023–25 regular and postseason JSON files. Use the six unmodified files identified in prepare_cfb_odds.py. Book selection by available pre-2025 pairs produced Bovada.
- [JDSB123 college basketball archive](https://github.com/JDSB123/ncaam-historical-data/blob/b8c207c4a663c7a4378ebd4b6f2a245549f05198/odds/normalized/odds_consolidated_canonical.csv) supplies spread and total lines. The adapter selects DraftKings by 2024 coverage and requires unique mappings, matching teams and a pregame timestamp. The model input has no prices for these lines.

## Preparation

Run here with the path variables set to the local originals. The college join is last. Several adapters require a fresh destination to avoid overwriting results.

```bash
python3 prepare_public_nfl.py "$NFL_GAMES" "$INPUT/nfl.csv"
python3 prepare_public_pro.py "$PINNACLE_CSV" "$INPUT"
python3 prepare_nba_history.py "$NBA_TOTALS_DIR" "$INPUT/nba_history.csv"
python3 prepare_nhl_history.py "$INPUT" "$INPUT/nhl_history.csv"
python3 prepare_nba_fill.py "$INPUT" "$INPUT/nba_fill.csv"
python3 prepare_nhl_fill.py "$INPUT" "$INPUT/nhl_fill.csv"
python3 prepare_cfb_odds.py "$CFBD_LINES_DIR" "$INPUT" "$INPUT/cfb_odds.csv"
python3 prepare_mbb_lines.py --folder "$INPUT" --source "$MBB_CSV"
python3 prepare_college_replay.py "$INPUT"
python3 - "$INPUT" <<'PY'
import hashlib, json, pathlib, sys
for name, row in json.loads(pathlib.Path("manifest.json").read_text())["inputs"].items():
    f = pathlib.Path(sys.argv[1]) / name
    if hashlib.sha256(f.read_bytes()).hexdigest() != row["sha256"]:
        raise SystemExit(f"Input differs from the research run: {name}")
PY
```

Return to the [results and scoring instructions](../STRATEGY_RESULTS.md). For new data or a changed model, preserve the original outputs and start a separately identified experiment.
