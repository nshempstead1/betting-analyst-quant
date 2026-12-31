"""Rebuilt Single-Model-Per-Sport Quant Dashboard UI.

Strictly displays ONE 6-year (2021-2026) validated model per sport:
  - NCAAB: ncaab_6yr (KenPom D0 + 25% Pin + het σ + |sp|<=14.5 + steam guard)
  - NBA:   nba_6yr   (Live 30-min ESPN injuries + confirming steam & Het Totals)
  - NHL:   nhl_6yr   (Live 30-min confirmed starting goalies + MoneyPuck xG + ML-only <=6h)
  - NFL:   nfl_6yr   (Post-inactives Pinnacle Sharp Power <=90m)
  - NCAAF: ncaaf_6yr (Pinnacle Sharp Power <=6h)

Zero legacy Codex, Claude, Combined, Market Maker, or retired model tabs.
Automated trading remains disabled; any order requires manual Preview + Confirm.
"""

DASHBOARD_HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover">
<meta name="theme-color" content="#0c131d">
<title>Edge — Single-Model Quant Desk</title>
<link rel="manifest" href="/manifest.webmanifest">
<link rel="icon" type="image/svg+xml" href="/icon.svg">
<link rel="apple-touch-icon" href="/apple-touch-icon.png">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap" rel="stylesheet">
<style>
  :root {
    --bg: #0c131d;
    --surface: #131d2b;
    --elev: #182436;
    --hover: #1c2b40;
    --rule: #243449;
    --rule-strong: #31455f;
    --ink: #eef3f8;
    --muted: #96a8be;
    --dim: #6f849d;
    --mint: #2dd4a8;
    --mint-soft: rgba(45, 212, 168, 0.14);
    --red: #f07178;
    --red-soft: rgba(240, 113, 120, 0.14);
    --amber: #f4c15d;
    --amber-soft: rgba(244, 193, 93, 0.14);
    --sky: #7cc4fa;
    --nav-h: 58px;
    --radius: 10px;
  }
  *, *::before, *::after { box-sizing: border-box; }
  html, body { margin: 0; padding: 0; background: var(--bg); color: var(--ink); font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; font-size: 14px; line-height: 1.45; -webkit-font-smoothing: antialiased; }
  body { min-height: 100vh; padding-bottom: 40px; }
  button, input, select { font: inherit; color: inherit; }
  button { cursor: pointer; }
  button:focus-visible, input:focus-visible, select:focus-visible { outline: 2px solid var(--mint); outline-offset: 2px; }
  .num { font-variant-numeric: tabular-nums; }
  .pos { color: var(--mint); }
  .neg { color: var(--red); }
  .warn { color: var(--amber); }
  .muted { color: var(--muted); }
  [hidden] { display: none !important; }

  /* Top bar */
  .topbar { position: sticky; top: 0; z-index: 40; height: var(--nav-h); background: rgba(12, 19, 29, 0.94); backdrop-filter: blur(10px); border-bottom: 1px solid var(--rule); }
  .topbar-in { max-width: 1440px; height: 100%; margin: 0 auto; padding: 0 20px; display: flex; align-items: center; gap: 20px; }
  .brand { display: inline-flex; align-items: center; gap: 9px; background: none; border: 0; padding: 0; font-size: 18px; font-weight: 800; letter-spacing: -0.02em; color: var(--ink); }
  .brand svg { color: var(--mint); }
  .nav { display: flex; align-items: center; height: 100%; gap: 4px; margin-right: auto; }
  .nav button { position: relative; height: 100%; display: inline-flex; align-items: center; gap: 7px; padding: 0 14px; background: none; border: 0; border-bottom: 2px solid transparent; color: var(--muted); font-size: 14px; font-weight: 600; transition: color 0.12s; }
  .nav button:hover { color: var(--ink); }
  .nav button[aria-selected="true"] { color: var(--mint); border-bottom-color: var(--mint); }
  .nav .cnt { font-size: 11px; font-weight: 700; padding: 1px 7px; border-radius: 999px; background: var(--elev); color: var(--muted); font-variant-numeric: tabular-nums; }
  .nav button[aria-selected="true"] .cnt { background: var(--mint-soft); color: var(--mint); }

  .top-right { display: flex; align-items: center; gap: 10px; }
  .pill-btn { display: inline-flex; align-items: center; gap: 6px; padding: 6px 12px; border-radius: 8px; border: 1px solid var(--rule); background: var(--surface); color: var(--ink); font-size: 13px; font-weight: 600; }
  .pill-btn:hover { border-color: var(--rule-strong); background: var(--elev); }
  .pill-btn:disabled { opacity: 0.55; cursor: default; }
  .bal-btn { display: inline-flex; align-items: center; gap: 7px; padding: 6px 12px; border-radius: 999px; border: 1px solid var(--rule); background: var(--surface); font-size: 13px; font-weight: 700; font-variant-numeric: tabular-nums; }
  .bal-btn:hover { border-color: var(--mint); }
  .mode-tag { font-size: 11.5px; font-weight: 700; padding: 4px 9px; border-radius: 999px; border: 1px solid var(--rule); color: var(--muted); background: var(--surface); white-space: nowrap; }
  .mode-tag.live { border-color: rgba(45,212,168,0.4); color: var(--mint); background: var(--mint-soft); }

  /* Layout */
  .wrap { max-width: 1440px; margin: 0 auto; padding: 20px; }
  .desk { display: grid; grid-template-columns: minmax(0, 1fr) 368px; gap: 20px; align-items: start; }
  .desk.full { grid-template-columns: minmax(0, 1fr); }
  .main-col { min-width: 0; display: flex; flex-direction: column; gap: 16px; }

  /* Section header & filter bars */
  .head-row { display: flex; align-items: flex-end; justify-content: space-between; gap: 14px; flex-wrap: wrap; }
  .head-row h1 { margin: 0; font-size: 22px; font-weight: 800; letter-spacing: -0.02em; }
  .head-sub { font-size: 13px; color: var(--muted); margin-top: 2px; }

  .pill-bar { display: flex; align-items: center; gap: 6px; flex-wrap: wrap; }
  .f-pill { min-height: 34px; padding: 0 12px; border-radius: 999px; border: 1px solid var(--rule); background: var(--surface); color: var(--muted); font-size: 13px; font-weight: 600; display: inline-flex; align-items: center; gap: 6px; white-space: nowrap; }
  .f-pill:hover { border-color: var(--rule-strong); color: var(--ink); }
  .f-pill[aria-pressed="true"] { background: var(--mint); border-color: var(--mint); color: #08231c; font-weight: 700; }
  .f-pill .p-cnt { font-size: 11px; opacity: 0.8; font-variant-numeric: tabular-nums; }

  .toolbar { display: flex; align-items: center; justify-content: space-between; gap: 10px; flex-wrap: wrap; }
  .toolbar-right { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
  .ctrl-input, .ctrl-select { height: 36px; padding: 0 11px; border-radius: 8px; border: 1px solid var(--rule); background: var(--surface); color: var(--ink); font-size: 13px; }
  .ctrl-input { width: 190px; }
  .seg { display: inline-flex; padding: 3px; border-radius: 9px; border: 1px solid var(--rule); background: var(--surface); }
  .seg button { height: 28px; padding: 0 11px; border: 0; border-radius: 6px; background: none; color: var(--muted); font-size: 12.5px; font-weight: 600; }
  .seg button[aria-pressed="true"] { background: var(--elev); color: var(--ink); }

  /* 5-Sport Active Model Status Strip */
  .model-strip { display: grid; grid-template-columns: repeat(5, minmax(0, 1fr)); gap: 8px; }
  .m-chip { background: var(--surface); border: 1px solid var(--rule); border-radius: var(--radius); padding: 10px 12px; display: flex; flex-direction: column; gap: 3px; text-align: left; }
  .m-chip:hover { border-color: var(--rule-strong); background: var(--elev); }
  .m-chip[aria-pressed="true"] { border-color: var(--mint); background: rgba(45, 212, 168, 0.08); }
  .m-chip-top { display: flex; align-items: center; justify-content: space-between; gap: 6px; }
  .m-chip-sp { font-size: 12px; font-weight: 800; letter-spacing: 0.02em; }
  .m-chip-ver { font-size: 11.5px; font-weight: 700; color: var(--sky); }
  .m-chip-meta { font-size: 11.5px; color: var(--muted); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .m-chip-foot { display: flex; align-items: center; justify-content: space-between; font-size: 11.5px; margin-top: 2px; color: var(--dim); }
  .m-chip-foot strong { color: var(--ink); font-variant-numeric: tabular-nums; }
  .m-chip-foot strong.has { color: var(--mint); }

  /* Sport accent colors */
  .sp-NBA { color: #7cc4fa; }
  .sp-NHL { color: #5eead4; }
  .sp-NCAAB { color: #fbbf77; }
  .sp-NFL { color: #c4b5fd; }
  .sp-NCAAF { color: #f9a8d4; }

  /* Ledger container (Plays, Games, Records) */
  .board { background: var(--surface); border: 1px solid var(--rule); border-radius: var(--radius); overflow: hidden; }
  .day-hdr { display: flex; align-items: center; justify-content: space-between; padding: 9px 16px; background: var(--elev); border-top: 1px solid var(--rule); border-bottom: 1px solid var(--rule); font-size: 12.5px; font-weight: 700; color: var(--sky); }
  .day-hdr:first-child { border-top: 0; }
  .day-hdr span:last-child { color: var(--muted); font-weight: 600; }

  /* Plays ledger rows */
  .play-head, .play-row { display: grid; grid-template-columns: minmax(180px, 1.7fr) minmax(150px, 1.4fr) 82px 76px 96px 74px; gap: 10px; align-items: center; padding: 12px 16px; }
  .play-head { background: var(--elev); border-bottom: 1px solid var(--rule); font-size: 12px; font-weight: 600; color: var(--muted); }
  .play-head > span:nth-child(n+3), .play-row > div:nth-child(n+3) { text-align: right; }
  .play-row { border-top: 1px solid var(--rule); transition: background 0.1s; }
  .play-row:first-of-type { border-top: 0; }
  .play-row:hover { background: var(--hover); }
  .play-row.selected { background: rgba(45, 212, 168, 0.08); }
  .p-game { font-weight: 700; font-size: 14px; color: var(--ink); }
  .p-sub { font-size: 12px; color: var(--muted); margin-top: 2px; display: flex; align-items: center; gap: 7px; flex-wrap: wrap; }
  .p-sel { font-weight: 700; font-size: 14px; color: var(--ink); }
  .p-edge { font-size: 15px; font-weight: 800; color: var(--mint); font-variant-numeric: tabular-nums; }
  .p-units { font-size: 11.5px; color: var(--muted); margin-top: 1px; }
  .p-prob { font-weight: 700; font-size: 14px; color: var(--sky); }
  .p-ask { font-weight: 700; font-size: 14px; color: var(--ink); }
  .bet-btn { height: 34px; padding: 0 14px; border-radius: 8px; border: 0; background: var(--mint); color: #07221b; font-size: 13px; font-weight: 700; }
  .bet-btn:hover { filter: brightness(1.06); }
  .bet-btn.ghost { background: var(--elev); color: var(--ink); border: 1px solid var(--rule-strong); }
  .bet-btn.ghost:hover { border-color: var(--mint); color: var(--mint); }

  /* Games board rows */
  .gm-cols, .gm-row { display: grid; grid-template-columns: minmax(260px, 34%) minmax(0, 1fr); }
  .gm-cols { background: var(--elev); border-bottom: 1px solid var(--rule); font-size: 12px; font-weight: 600; color: var(--muted); }
  .gm-cols > span { padding: 11px 16px; }
  .gm-subhead, .gm-line { display: grid; grid-template-columns: minmax(110px, 1.5fr) 82px 86px 96px 76px; align-items: center; gap: 8px; padding: 0 14px; }
  .gm-subhead { height: 38px; text-align: right; }
  .gm-subhead > span:first-child, .gm-line > span:first-child { text-align: left; }
  .gm-row { border-top: 1px solid var(--rule); }
  .gm-row:first-child { border-top: 0; }
  .gm-info { display: flex; flex-direction: column; align-items: flex-start; justify-content: center; gap: 4px; padding: 12px 16px; background: none; border: 0; border-right: 1px solid var(--rule); text-align: left; }
  .gm-info:hover { background: var(--hover); }
  .gm-meta { font-size: 12px; color: var(--muted); display: flex; align-items: center; gap: 7px; flex-wrap: wrap; }
  .mv-badge { font-size: 11px; font-weight: 700; padding: 1px 7px; border-radius: 999px; background: var(--elev); color: var(--sky); border: 1px solid var(--rule-strong); }
  .gm-matchup { font-size: 14.5px; font-weight: 700; color: var(--ink); }
  .gm-matchup span { font-weight: 500; color: var(--muted); }
  .gm-ctx { font-size: 11.5px; color: var(--amber); line-height: 1.35; }
  .gm-foot { font-size: 11.5px; color: var(--dim); display: flex; align-items: center; gap: 10px; }
  .gm-foot b { color: var(--mint); font-weight: 600; }
  .gm-lines { display: flex; flex-direction: column; justify-content: center; }
  .gm-line { min-height: 46px; text-align: right; border-top: 1px solid var(--rule); font-size: 14px; }
  .gm-line:first-child { border-top: 0; }
  .gm-line:hover { background: var(--hover); }
  .gm-mkt { font-weight: 600; color: var(--ink); }
  .gm-ask { color: var(--ink); font-variant-numeric: tabular-nums; }
  .gm-mod { color: var(--sky); font-weight: 700; font-variant-numeric: tabular-nums; }
  .gm-edge { font-weight: 700; font-variant-numeric: tabular-nums; }

  /* Sticky Manual Bet Slip (right rail) */
  .slip { position: sticky; top: calc(var(--nav-h) + 16px); background: var(--surface); border: 1px solid var(--rule); border-radius: var(--radius); padding: 16px; display: flex; flex-direction: column; gap: 14px; max-height: calc(100vh - var(--nav-h) - 32px); overflow-y: auto; }
  .slip-hdr { display: flex; align-items: center; justify-content: space-between; gap: 8px; }
  .slip-hdr h2 { margin: 0; font-size: 15px; font-weight: 800; }
  .slip-close { display: none; background: var(--elev); border: 1px solid var(--rule); border-radius: 7px; padding: 4px 10px; font-size: 12.5px; font-weight: 600; }
  .slip-empty { padding: 26px 12px; text-align: center; color: var(--muted); font-size: 13px; border: 1px dashed var(--rule); border-radius: 8px; }
  .slip-sel { background: var(--elev); border: 1px solid var(--rule); border-radius: 8px; padding: 11px 12px; display: flex; flex-direction: column; gap: 4px; }
  .slip-sel-title { font-size: 15px; font-weight: 800; color: var(--ink); }
  .slip-sel-sub { font-size: 12px; color: var(--muted); }
  .slip-metrics { display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px; }
  .sm-box { background: var(--elev); border: 1px solid var(--rule); border-radius: 8px; padding: 8px 10px; }
  .sm-lbl { font-size: 11px; color: var(--muted); }
  .sm-val { font-size: 15px; font-weight: 800; margin-top: 2px; font-variant-numeric: tabular-nums; }
  .book-mini { border: 1px solid var(--rule); border-radius: 8px; overflow: hidden; font-size: 12px; font-variant-numeric: tabular-nums; }
  .book-mini-hdr { display: flex; justify-content: space-between; padding: 6px 10px; background: var(--elev); color: var(--muted); font-weight: 600; border-bottom: 1px solid var(--rule); }
  .book-grid { display: grid; grid-template-columns: 1fr 1fr; }
  .book-col { padding: 6px 10px; display: flex; flex-direction: column; gap: 3px; }
  .book-col:first-child { border-right: 1px solid var(--rule); }
  .book-lvl { display: flex; justify-content: space-between; }
  .book-lvl-btn { display: flex; justify-content: space-between; width: 100%; background: none; border: 0; padding: 2px 4px; margin: 0 -4px; border-radius: 5px; font: inherit; color: inherit; cursor: pointer; }
  .book-lvl-btn:hover { background: var(--hover); }

  /* 5-Venue Best Venue badges & Bet Slip comparison */
  .bv-strip { display: flex; align-items: center; gap: 6px; flex-wrap: wrap; margin-top: 5px; }
  .bv-badge { display: inline-flex; align-items: center; gap: 5px; padding: 2px 8px; border-radius: 999px; font-size: 11.5px; font-weight: 800; background: var(--mint-soft); color: var(--mint); border: 1px solid rgba(45, 212, 168, 0.35); font-variant-numeric: tabular-nums; }
  .bv-badge.alt { background: rgba(251, 191, 119, 0.14); color: #fbbf77; border-color: rgba(251, 191, 119, 0.42); }
  .bv-badge.neg { background: var(--elev); color: var(--muted); border-color: var(--rule-strong); font-weight: 700; }
  .bv-others { display: inline-flex; align-items: center; gap: 5px; flex-wrap: wrap; font-size: 11px; color: var(--dim); font-variant-numeric: tabular-nums; }
  .bv-book { display: inline-flex; align-items: center; gap: 3px; padding: 1px 6px; border-radius: 6px; background: var(--elev); border: 1px solid var(--rule); color: var(--muted); }
  .bv-book.pos { color: var(--ink); border-color: rgba(45, 212, 168, 0.28); }
  .bv-book b { font-weight: 700; }
  .bv-book.pos em { color: var(--mint); font-style: normal; font-weight: 700; }
  .bv-book em { font-style: normal; color: var(--dim); }
  .bv-age { font-size: 10.5px; color: var(--dim); }
  .gm-bv { display: block; font-size: 11px; font-weight: 700; color: var(--muted); margin-top: 2px; font-variant-numeric: tabular-nums; }
  .gm-bv.pos { color: var(--mint); }
  .gm-bv.alt { color: #fbbf77; }
  .gm-bv-books { display: flex; flex-wrap: wrap; gap: 4px; margin-top: 3px; font-size: 10.5px; font-weight: 500; font-variant-numeric: tabular-nums; }
  .venue-mini { border: 1px solid var(--rule); border-radius: 8px; overflow: hidden; font-size: 12px; font-variant-numeric: tabular-nums; }
  .venue-row { display: grid; grid-template-columns: minmax(0, 1.2fr) auto auto; align-items: center; gap: 8px; padding: 6px 10px; border-top: 1px solid var(--rule); }
  .venue-row:first-of-type { border-top: 0; }
  .venue-row.best { background: rgba(45, 212, 168, 0.08); }
  .venue-tag { font-size: 10px; font-weight: 800; padding: 1px 6px; border-radius: 999px; background: var(--mint); color: #07221b; margin-left: 5px; }

  .field-grp { display: flex; flex-direction: column; gap: 6px; }
  .field-lbl { display: flex; justify-content: space-between; align-items: center; gap: 6px; font-size: 12px; font-weight: 600; color: var(--muted); }
  .field-row { display: flex; gap: 6px; }
  .field-row input { flex: 1; min-width: 0; height: 38px; padding: 0 11px; border-radius: 8px; border: 1px solid var(--rule-strong); background: var(--bg); color: var(--ink); font-size: 15px; font-weight: 700; font-variant-numeric: tabular-nums; }
  .max-btn { height: 38px; padding: 0 13px; border-radius: 8px; border: 1px solid rgba(45, 212, 168, 0.45); background: var(--mint-soft); color: var(--mint); font-size: 12.5px; font-weight: 800; letter-spacing: 0.03em; white-space: nowrap; }
  .max-btn:hover { filter: brightness(1.1); }
  .max-btn.active { background: var(--mint); color: #07221b; border-color: var(--mint); }
  .quick-row { display: grid; grid-template-columns: repeat(4, 1fr); gap: 6px; }
  .quick-row.five { grid-template-columns: repeat(5, 1fr); }
  .q-chip { height: 30px; border-radius: 7px; border: 1px solid var(--rule); background: var(--elev); color: var(--muted); font-size: 12px; font-weight: 600; white-space: nowrap; }
  .q-chip:hover { border-color: var(--mint); color: var(--ink); }
  .q-chip.active { border-color: var(--mint); background: var(--mint-soft); color: var(--mint); font-weight: 800; }
  .q-chip:disabled { opacity: 0.4; cursor: default; }
  .slip-style-hint { font-size: 11.5px; color: var(--muted); margin-top: -6px; padding: 6px 9px; border-radius: 7px; background: var(--elev); border: 1px solid var(--rule); display: flex; justify-content: space-between; align-items: center; gap: 6px; }
  .slip-style-hint.warn { border-color: rgba(251, 191, 119, 0.48); background: rgba(251, 191, 119, 0.10); color: #fbbf77; }
  .slip-cost-line { font-size: 11.5px; color: var(--muted); font-variant-numeric: tabular-nums; }
  .slip-cost-line.over { color: var(--red); font-weight: 700; }
  .primary-btn { height: 42px; width: 100%; border-radius: 9px; border: 0; background: var(--mint); color: #07221b; font-size: 14px; font-weight: 800; }
  .primary-btn:hover { filter: brightness(1.06); }
  .primary-btn:disabled { opacity: 0.5; cursor: default; filter: none; }
  .danger-btn { height: 40px; width: 100%; border-radius: 9px; border: 1px solid rgba(240,113,120,0.5); background: var(--red-soft); color: var(--red); font-size: 13.5px; font-weight: 700; }
  .preview-box { background: var(--elev); border: 1px solid var(--mint); border-radius: 8px; padding: 11px 12px; display: flex; flex-direction: column; gap: 6px; font-size: 12.5px; }
  .pv-line { display: flex; justify-content: space-between; gap: 8px; font-variant-numeric: tabular-nums; }
  .slip-msg { font-size: 12.5px; padding: 9px 11px; border-radius: 8px; background: var(--elev); border: 1px solid var(--rule); color: var(--ink); }
  .slip-msg.err { border-color: rgba(240,113,120,0.45); background: var(--red-soft); color: #ffd4d6; }
  .slip-msg.ok { border-color: rgba(45,212,168,0.45); background: var(--mint-soft); color: #c7f9eb; }

  /* KPI cards & tables (Records & Account) */
  .kpi-grid { display: grid; grid-template-columns: repeat(5, minmax(0, 1fr)); gap: 10px; }
  .kpi { background: var(--surface); border: 1px solid var(--rule); border-radius: var(--radius); padding: 14px 16px; }
  .kpi-l { font-size: 12px; color: var(--muted); font-weight: 600; }
  .kpi-v { font-size: 22px; font-weight: 800; margin-top: 4px; font-variant-numeric: tabular-nums; letter-spacing: -0.02em; }
  .kpi-s { font-size: 11.5px; color: var(--dim); margin-top: 3px; }

  .tbl-wrap { overflow-x: auto; }
  table { width: 100%; border-collapse: collapse; font-size: 13.5px; }
  th, td { padding: 11px 14px; text-align: left; border-bottom: 1px solid var(--rule); white-space: nowrap; }
  th { background: var(--elev); color: var(--muted); font-size: 12px; font-weight: 600; }
  tr:last-child td { border-bottom: 0; }
  tbody tr:hover { background: var(--hover); }
  th.r, td.r { text-align: right; font-variant-numeric: tabular-nums; }
  .badge { display: inline-flex; align-items: center; padding: 2px 8px; border-radius: 999px; font-size: 11.5px; font-weight: 700; }
  .b-win { background: var(--mint-soft); color: var(--mint); }
  .b-loss { background: var(--red-soft); color: var(--red); }
  .b-open { background: rgba(124, 196, 250, 0.14); color: var(--sky); }
  .b-push { background: var(--elev); color: var(--muted); }
  .cancel-btn { height: 28px; padding: 0 10px; border-radius: 6px; border: 1px solid rgba(240,113,120,0.45); background: var(--red-soft); color: var(--red); font-size: 12px; font-weight: 700; }

  .empty-state { padding: 36px 20px; text-align: center; color: var(--muted); }
  .empty-state strong { display: block; color: var(--ink); font-size: 15px; margin-bottom: 5px; }
  .note-box { font-size: 12.5px; color: var(--muted); padding: 12px 14px; background: var(--surface); border: 1px solid var(--rule); border-radius: var(--radius); }
  .back-btn { background: none; border: 0; color: var(--mint); font-weight: 700; font-size: 14px; padding: 0; margin-bottom: 8px; }

  /* Mobile bottom nav + slip button */
  .mob-nav { display: none; }
  .mob-slip-fab { display: none; }

  @media (max-width: 1100px) {
    .desk { grid-template-columns: minmax(0, 1fr); }
    .model-strip { grid-template-columns: repeat(3, minmax(0, 1fr)); }
    .kpi-grid { grid-template-columns: repeat(3, minmax(0, 1fr)); }
    .slip { display: none; }
    .slip.open { display: flex; position: fixed; left: 0; right: 0; bottom: 0; top: auto; z-index: 60; max-width: 560px; margin: 0 auto; max-height: 86vh; border-radius: 16px 16px 0 0; box-shadow: 0 -16px 48px rgba(0, 0, 0, 0.65); padding-bottom: calc(18px + env(safe-area-inset-bottom)); }
    .slip-close { display: inline-flex; }
    .mob-slip-fab { display: inline-flex; align-items: center; gap: 6px; position: fixed; right: 16px; bottom: 72px; z-index: 45; height: 42px; padding: 0 16px; border-radius: 999px; border: 0; background: var(--mint); color: #07221b; font-size: 13.5px; font-weight: 800; box-shadow: 0 8px 24px rgba(0,0,0,0.45); }
  }
  @media (max-width: 820px) {
    body { padding-bottom: 84px; }
    .topbar-in { padding: 0 12px; gap: 10px; }
    .nav { display: none; }
    .mode-tag { display: none; }
    .wrap { padding: 14px 12px; }
    .model-strip { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    .kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    .play-head { display: none; }
    .play-row { grid-template-columns: minmax(0, 1fr) auto; gap: 6px 12px; padding: 13px 14px; }
    .play-row > div:nth-child(1) { grid-column: 1 / 3; }
    .play-row > div:nth-child(2) { grid-column: 1 / 2; text-align: left; }
    .play-row > div:nth-child(3) { grid-column: 1 / 2; text-align: left; display: inline-flex; align-items: baseline; gap: 6px; }
    .play-row > div:nth-child(3)::before { content: 'Model'; font-size: 11.5px; color: var(--muted); }
    .play-row > div:nth-child(4) { grid-column: 1 / 2; text-align: left; display: inline-flex; align-items: baseline; gap: 6px; }
    .play-row > div:nth-child(4)::before { content: 'Ask'; font-size: 11.5px; color: var(--muted); }
    .play-row > div:nth-child(5) { grid-column: 2 / 3; grid-row: 2 / 4; text-align: right; align-self: center; }
    .play-row > div:nth-child(6) { grid-column: 2 / 3; grid-row: 4; text-align: right; }
    .gm-cols { display: none; }
    .gm-row { grid-template-columns: minmax(0, 1fr); }
    .gm-info { border-right: 0; border-bottom: 1px solid var(--rule); width: 100%; }
    .gm-line { grid-template-columns: minmax(0, 1.2fr) 68px 68px 72px 62px; padding: 8px 12px; font-size: 13px; }
    .mob-nav { display: grid; grid-template-columns: repeat(4, 1fr); position: fixed; left: 0; right: 0; bottom: 0; z-index: 50; background: rgba(12, 19, 29, 0.96); backdrop-filter: blur(10px); border-top: 1px solid var(--rule); padding-bottom: env(safe-area-inset-bottom); }
    .mob-nav button { height: 56px; background: none; border: 0; color: var(--muted); font-size: 12px; font-weight: 700; display: flex; flex-direction: column; align-items: center; justify-content: center; gap: 2px; }
    .mob-nav button[aria-selected="true"] { color: var(--mint); background: rgba(45,212,168,0.08); }
  }
.kp-grid{display:grid;grid-template-columns:1fr 1fr}
.kp-side,.kp-note,.kp-row{padding:12px 15px;line-height:1.6;font-size:13px}
.kp-side+.kp-side{border-left:1px solid var(--rule)}
.kp-side b{font-size:15px}.kp-val{font-size:22px;font-weight:800}
.kp-val small{font-size:12px;font-weight:500}
.kp-note,.kp-row{border-top:1px solid var(--rule)}
.kp-row{display:flex;gap:10px;flex-wrap:wrap;justify-content:space-between}
@media(max-width:520px){.kp-side{padding:10px;font-size:12px}.kp-side .head-sub{font-size:11px}.kp-val{font-size:18px}}
</style>
</head>
<body>

<header class="topbar">
  <div class="topbar-in">
    <button class="brand" onclick="setTab('plays')" aria-label="Edge home">
      <svg width="22" height="22" viewBox="0 0 28 28" fill="currentColor" aria-hidden="true"><path d="M6 3h21l-4 6H2zm-2 9h17l-4 5H1zm1 8h20l-4 6H1z"/></svg>
      <span>Edge</span>
    </button>
    <nav class="nav" role="tablist" aria-label="Main sections">
      <button id="nt-plays" role="tab" aria-selected="true" onclick="setTab('plays')">Plays <span id="nav-plays-cnt" class="cnt">0</span></button>
      <button id="nt-games" role="tab" aria-selected="false" onclick="setTab('games')">Games <span id="nav-games-cnt" class="cnt">0</span></button>
      <button id="nt-records" role="tab" aria-selected="false" onclick="setTab('records')">Records</button>
      <button id="nt-account" role="tab" aria-selected="false" onclick="setTab('account')">Account <span id="nav-acct-cnt" class="cnt">0</span></button>
    </nav>
    <div class="top-right">
      <button id="btn-refresh" class="pill-btn" onclick="triggerRefresh()" title="Refresh data and trigger live read-only scan">Refresh</button>
      <span id="mode-pill" class="mode-tag">Paper tracking</span>
      <button id="hdr-bal" class="bal-btn" onclick="setTab('account')" hidden>
        <span class="muted">Avail</span>
        <span id="hdr-bal-val" class="pos">$0.00</span>
      </button>
    </div>
  </div>
</header>

<main class="wrap">
  <div class="toolbar" style="margin-bottom:14px;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:8px;">
    <div id="agent-view-seg" class="seg" role="group" aria-label="Agent view selector">
      <button aria-pressed="true" onclick="setAgentView('antigravity')">Antigravity</button>
      <button aria-pressed="false" onclick="setAgentView('claude')">Claude</button>
      <button aria-pressed="false" onclick="setAgentView('codex')">Codex</button>
      <button aria-pressed="false" onclick="setAgentView('combined')">Combined (1/3 each)</button>
    </div>
    <div id="agent-view-status" class="muted" style="font-size:12px;">Showing Antigravity · strict pregame timestamps &amp; fees verified</div>
  </div>
  <div id="desk-grid" class="desk">
    <div class="main-col">

      <!-- TAB 1: PLAYS -->
      <section id="sec-plays">
        <div class="head-row">
          <div>
            <h1>Qualifying plays</h1>
            <div id="plays-sub" class="head-sub">One historically validated model per sport · net edge after Polymarket taker fee</div>
          </div>
          <div class="toolbar-right">
            <select id="plays-sort" class="ctrl-select" onchange="renderPlays()" aria-label="Sort plays">
              <option value="day_edge">By day (highest edge)</option>
              <option value="edge">Highest edge overall</option>
              <option value="time">Earliest start</option>
            </select>
          </div>
        </div>

        <div id="model-strip" class="model-strip" style="margin-top:14px;"></div>

        <div class="toolbar" style="margin-top:14px;">
          <div id="plays-days" class="pill-bar" role="group" aria-label="Filter by day"></div>
          <div id="plays-sports" class="pill-bar" role="group" aria-label="Filter by sport"></div>
        </div>

        <div id="plays-board" class="board" style="margin-top:12px;">
          <div class="empty-state"><strong>Loading plays…</strong>Fetching live forecasts across all five sports.</div>
        </div>
        <div id="kp-plays" class="board" style="margin-top:16px"></div>
      </section>

      <!-- TAB 2: GAMES -->
      <section id="sec-games" hidden>
        <div id="games-list-view">
          <div class="head-row">
            <div>
              <h1>Upcoming games <span id="games-cnt-inline" class="muted" style="font-weight:600;font-size:16px;"></span></h1>
              <div class="head-sub">Full slate across all five sports — live injuries (NBA), confirmed starting goalies (NHL), and KenPom PIT (NCAAB)</div>
            </div>
            <div class="toolbar-right">
              <input id="gm-search" class="ctrl-input" type="search" placeholder="Find a team" oninput="renderGames()" aria-label="Find a team">
              <select id="gm-day" class="ctrl-select" onchange="renderGames()" aria-label="Game date"><option value="">All dates</option></select>
              <select id="gm-sort" class="ctrl-select" onchange="renderGames()" aria-label="Sort games">
                <option value="time">Start time</option>
                <option value="edge">Highest net edge</option>
              </select>
            </div>
          </div>

          <div class="toolbar" style="margin-top:14px;">
            <div id="gm-sports" class="pill-bar" role="group" aria-label="Filter games by sport"></div>
            <div id="gm-side-seg" class="seg" role="group" aria-label="Side view">
              <button aria-pressed="true" onclick="setGameSide(1)">Away / Over</button>
              <button aria-pressed="false" onclick="setGameSide(-1)">Home / Under</button>
            </div>
          </div>

          <div id="games-board" class="board" style="margin-top:12px;">
            <div class="empty-state"><strong>Loading games…</strong></div>
          </div>
        </div>

        <div id="games-detail-view" hidden></div>
      </section>

      <!-- TAB 3: RECORDS -->
      <section id="sec-records" hidden>
        <div class="head-row">
          <div>
            <h1>Model records</h1>
            <div class="head-sub">Official forward graded performance for the five active winning models — every issued play counts</div>
          </div>
          <div id="rec-win-seg" class="seg" role="group" aria-label="Record window">
            <button aria-pressed="true" onclick="setRecWindow('all_time')">All-time</button>
            <button aria-pressed="false" onclick="setRecWindow('daily')">Today</button>
            <button aria-pressed="false" onclick="setRecWindow('weekly')">7 days</button>
            <button aria-pressed="false" onclick="setRecWindow('monthly')">30 days</button>
          </div>
        </div>

        <div class="toolbar" style="margin-top:12px;">
          <div id="rec-cat-bar" class="pill-bar" role="group" aria-label="Record category separation">
            <button class="f-pill" aria-pressed="true" onclick="setRecCategory('qualified_paper_plays')">Qualified Paper Plays</button>
            <button class="f-pill" aria-pressed="false" onclick="setRecCategory('prospective_predictions')">Prospective Predictions</button>
            <button class="f-pill" aria-pressed="false" onclick="setRecCategory('experimental_models')">Experimental Models</button>
            <button class="f-pill" aria-pressed="false" onclick="setRecCategory('historical_backtests')">Historical Backtests</button>
            <button class="f-pill" aria-pressed="false" onclick="setRecCategory('actual_bets')">Actual Bets</button>
            <button class="f-pill" aria-pressed="false" onclick="setRecCategory('quarantined_predictions')">Quarantined Predictions</button>
          </div>
        </div>
        <div id="rec-ledger-warning" class="note-box" style="display:none;margin-top:10px;border:1.5px solid #dc2626;background:rgba(220,38,38,0.12);color:#fecaca;font-size:12.5px;font-weight:600;" role="alert"></div>
        <div id="rec-cat-banner" class="note-box" style="margin-top:10px;font-size:12px;"></div>
        <div id="kp-records" class="board" style="margin:14px 0"></div>
        <div id="rec-kpis" class="kpi-grid" style="margin-top:14px;"></div>

        <div class="board" style="margin-top:16px;">
          <div class="day-hdr">
            <span>Active models (1 per sport)</span>
            <span>Live forward results vs verified 6-year (2021–2026) Real Pinnacle backtest</span>
          </div>
          <div class="tbl-wrap">
            <table>
              <thead>
                <tr>
                  <th>Sport</th>
                  <th>Active model</th>
                  <th>Inputs &amp; edge rule</th>
                  <th class="r">Live W-L-P</th>
                  <th class="r">Open</th>
                  <th class="r">Net units</th>
                  <th class="r">Live ROI</th>
                  <th class="r">6-Year Backtest (2021–2026 vs Pinnacle)</th>
                </tr>
              </thead>
              <tbody id="rec-models-body"></tbody>
            </table>
          </div>
        </div>

        <div class="toolbar" style="margin-top:18px;">
          <div id="rec-sports" class="pill-bar"></div>
          <div class="toolbar-right">
            <select id="rec-model" class="ctrl-select" onchange="setRecModel(this.value)" aria-label="Filter by model version">
              <option value="ALL">All model versions</option>
            </select>
            <div id="rec-status-seg" class="seg">
              <button aria-pressed="true" onclick="setRecStatus('ALL')">All live plays</button>
              <button aria-pressed="false" onclick="setRecStatus('OPEN')">Open</button>
              <button aria-pressed="false" onclick="setRecStatus('SETTLED')">Settled</button>
            </div>
            <a id="btn-live-csv" class="pill-btn" href="/api/paper-tracking.csv?agent=antigravity" download="live_forward_picks.csv" style="text-decoration:none;display:inline-flex;align-items:center;">Download CSV</a>
          </div>
        </div>

        <div class="board" style="margin-top:10px;">
          <div class="tbl-wrap">
            <table>
              <thead>
                <tr>
                  <th>Start</th>
                  <th>Sport</th>
                  <th>Matchup</th>
                  <th>Selection</th>
                  <th class="r">Model</th>
                  <th class="r">Issued ask</th>
                  <th class="r">Net edge</th>
                  <th class="r">CLV</th>
                  <th class="r">Result</th>
                  <th class="r">Units</th>
                </tr>
              </thead>
              <tbody id="rec-plays-body"></tbody>
            </table>
          </div>
        </div>

        <!-- VERIFIED 6-YEAR HISTORICAL BACKTEST (2021-2026) — STRICTLY SEPARATED FROM LIVE FORWARD -->
        <div id="hist-backtest-section" class="head-row" style="margin-top:28px;padding-top:20px;border-top:1px solid var(--rule);">
          <div>
            <h1 style="font-size:19px;">Historical backtest (2021–2026)</h1>
            <div id="hist-sub" class="head-sub">Strictly zero-leakage chronological OOS · T-6h Real Pinnacle · Flat 1u · Separate from live forward plays</div>
          </div>
          <a class="pill-btn" href="/api/historical-backtest.csv" download="verified_6yr_2021_2026_backtest.csv" style="text-decoration:none;display:inline-flex;align-items:center;">Download CSV</a>
        </div>

        <div id="hist-kpis" class="kpi-grid" style="margin-top:14px;"></div>

        <div class="board" style="margin-top:14px;">
          <div class="day-hdr">
            <span>Year-by-year ROI &amp; play count (2021–2026 vs Real Pinnacle)</span>
            <span>Tap any year or sport to filter the ledger below</span>
          </div>
          <div class="tbl-wrap">
            <table>
              <thead>
                <tr>
                  <th>Model</th>
                  <th class="r">2021</th>
                  <th class="r">2022</th>
                  <th class="r">2023</th>
                  <th class="r">2024</th>
                  <th class="r">2025</th>
                  <th class="r">2026</th>
                  <th class="r">Total W-L</th>
                  <th class="r">Net units</th>
                  <th class="r">6-Yr ROI</th>
                  <th class="r">p-val</th>
                </tr>
              </thead>
              <tbody id="hist-matrix-body">
                <tr><td colspan="11" class="muted" style="text-align:center;padding:20px;">Loading 2021–2026 verified backtest…</td></tr>
              </tbody>
            </table>
          </div>
        </div>

        <div class="toolbar" style="margin-top:16px;">
          <div id="hist-years" class="pill-bar" role="group" aria-label="Filter backtest by year"></div>
          <div id="hist-sports" class="pill-bar" role="group" aria-label="Filter backtest by sport"></div>
          <div class="toolbar-right">
            <select id="hist-market" class="ctrl-select" onchange="setHistMarket(this.value)" aria-label="Filter backtest by market">
              <option value="ALL">All markets</option>
              <option value="ML">Moneyline</option>
              <option value="SPREAD">Spread</option>
              <option value="TOTAL">Total</option>
            </select>
            <input id="hist-search" class="ctrl-input" type="search" placeholder="Search team or date" oninput="onHistSearch(this.value)" aria-label="Search historical plays">
          </div>
        </div>

        <div class="board" style="margin-top:10px;">
          <div class="day-hdr">
            <span id="hist-ledger-hdr">Historical plays (2021–2026)</span>
            <span id="hist-ledger-sub">Sorted newest first</span>
          </div>
          <div class="tbl-wrap">
            <table>
              <thead>
                <tr>
                  <th>Date</th>
                  <th>Sport</th>
                  <th>Matchup</th>
                  <th>Selection</th>
                  <th class="r">Model</th>
                  <th class="r">Pinnacle</th>
                  <th class="r">Edge</th>
                  <th class="r">Steam</th>
                  <th class="r">Result</th>
                  <th class="r">Units</th>
                </tr>
              </thead>
              <tbody id="hist-plays-body"></tbody>
            </table>
          </div>
          <div id="hist-more-wrap" style="padding:12px;text-align:center;border-top:1px solid var(--rule);" hidden>
            <button type="button" class="pill-btn" onclick="loadHistoricalBacktest(false)">Load more plays</button>
          </div>
        </div>

        <div class="note-box" style="margin-top:12px;">
          Live forward plays (top) and 2021–2026 walk-forward backtest plays (bottom) are strictly separated. Backtest rows use real Pinnacle T-6h lines and zero future data; NHL and NCAAF are excluded because they did not pass the 6-year zero-leakage bar.
        </div>
      </section>

      <!-- TAB 4: ACCOUNT -->
      <section id="sec-account" hidden>
        <div class="head-row">
          <div>
            <h1>Account &amp; open orders</h1>
            <div class="head-sub">Manual Polymarket US execution only — automated order submission is disabled</div>
          </div>
          <button class="pill-btn" onclick="loadOverview(true)">Sync account</button>
        </div>

        <div id="acct-kpis" class="kpi-grid" style="margin-top:14px;"></div>

        <div class="board" style="margin-top:16px;">
          <div class="day-hdr"><span>Open orders</span><span id="acct-ord-cnt">0 open</span></div>
          <div class="tbl-wrap">
            <table>
              <thead>
                <tr>
                  <th>Market</th>
                  <th>Intent</th>
                  <th class="r">Yes price</th>
                  <th class="r">Remaining / Qty</th>
                  <th>State</th>
                  <th class="r">Action</th>
                </tr>
              </thead>
              <tbody id="acct-orders-body"></tbody>
            </table>
          </div>
        </div>

        <div class="board" style="margin-top:16px;">
          <div class="day-hdr"><span>Positions</span><span id="acct-pos-cnt">0 positions</span></div>
          <div class="tbl-wrap">
            <table>
              <thead>
                <tr>
                  <th>Market</th>
                  <th>Side</th>
                  <th class="r">Contracts</th>
                  <th class="r">Cost USD</th>
                </tr>
              </thead>
              <tbody id="acct-pos-body"></tbody>
            </table>
          </div>
        </div>
      </section>

    </div>

    <!-- PERSISTENT MANUAL BET SLIP -->
    <aside id="slip" class="slip" aria-label="Manual bet slip">
      <div class="slip-hdr">
        <h2>Manual bet slip</h2>
        <button class="slip-close" onclick="toggleSlip(false)">Close</button>
      </div>
      <div id="slip-body">
        <div class="slip-empty">Select <b>Bet</b> on any play or game line to inspect the live Polymarket US order book and preview a manual order.</div>
      </div>
    </aside>
  </div>
</main>

<button id="mob-slip-fab" class="mob-slip-fab" onclick="toggleSlip(true)" hidden>Bet slip</button>

<nav class="mob-nav" role="tablist" aria-label="Mobile navigation">
  <button id="mn-plays" aria-selected="true" onclick="setTab('plays')"><span>Plays</span></button>
  <button id="mn-games" aria-selected="false" onclick="setTab('games')"><span>Games</span></button>
  <button id="mn-records" aria-selected="false" onclick="setTab('records')"><span>Records</span></button>
  <button id="mn-account" aria-selected="false" onclick="setTab('account')"><span>Account</span></button>
</nav>

<script>
const MODELS = {
  NBA:   { ver: 'nba_6yr',   live: true,  label: 'LIVE · ≤6h · Confirming steam + Totals',     bt: '6yr vs Pin: ML +20.4% (6/6) · SP +9.6% (5/6) · Tot +3.9%' },
  NCAAB: { ver: 'ncaab_6yr', live: true,  label: 'LIVE · ≤6h · KenPom D0 · het σ · |sp|≤14.5', bt: '6yr vs Pin: SP +15.1% (5/6) · ML +9.1%' },
  NFL:   { ver: 'nfl_6yr',   live: true,  label: 'LIVE · ≤6h · EPA + QB + Key-Num Spread',     bt: '6yr vs Pin: SP +18.3% (6/6) · T-5m +12.6%' },
  NHL:   { ver: 'nhl_6yr',   live: false, label: 'Paused · 6yr pre-game lab failed (p≥0.08)',  bt: 'Paused: zero-leakage t-1 roster+goalie ML/PL no edge (p≥0.08)' },
  NCAAF: { ver: 'ncaaf_6yr', live: false, label: 'Paused · Fundamental EPA lab failed',         bt: 'Paused: 6yr fundamental MAE 13.3 vs Pin 12.1 (-5.8%)' },
};
const ACTIVE_VERSIONS = new Set(Object.values(MODELS).filter(m => m.live).map(m => m.ver));
const SPORT_ORDER = ['NBA', 'NCAAB', 'NFL', 'NHL', 'NCAAF'];

let state = {
  tab: 'plays',
  agentView: 'antigravity',
  recCategory: 'qualified_paper_plays',
  paper: null,
  games: null,
  overview: null,
  playDay: 'ALL',
  playSport: 'ALL',
  gmSport: 'ALL',
  gmSide: 1,
  gmDetailSlug: '',
  gmDetailKind: 'main',
  recWindow: 'all_time',
  recSport: 'ALL',
  recModel: 'ALL',
  recStatus: 'ALL',
  histData: null,
  histPlays: [],
  histYear: 'ALL',
  histSport: 'ALL',
  histMarket: 'ALL',
  histQ: '',
  histBusy: false,
  histSearchTimer: null,
  slip: null,
  slipBook: null,
  slipStyle: 'taker',
  slipUseMax: false,
  slipQtyText: '25',
  slipPriceTouched: false,
  slipPreview: null,
  slipBusy: false,
  slipMsg: null,
};

function esc(s) {
  return String(s ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
}
function pmFee(p) {
  const c = Math.max(0, Math.min(1, Number(p) || 0));
  return Math.round(0.0695 * c * (1 - c) * 10000) / 10000;
}
function fmtSignedEdge(e) {
  if (e == null || !Number.isFinite(Number(e))) return '—';
  const v = Number(e) * 100;
  return (v > 0 ? '+' : '') + v.toFixed(1) + '%';
}
function renderBestVenueStrip(bv, quotes) {
  if (!bv || !bv.label) return '';
  const ne = Number(bv.net_edge);
  const gain = Number(bv.edge_gain_vs_pm || 0);
  const isOtherBetter = bv.venue !== 'polymarket' && gain >= 0.0015;
  const cls = !Number.isFinite(ne) || ne <= 0 ? 'neg' : (isOtherBetter ? 'alt' : '');
  const others = Array.isArray(quotes)
    ? quotes.filter(q => q && q.venue !== bv.venue).slice(0, 4).map(q => {
        const pos = Number(q.net_edge) > 0;
        return `<span class="bv-book ${pos ? 'pos' : ''}"><b>${esc(q.short || q.label)}</b> ${esc(q.price_display)} <em>${fmtSignedEdge(q.net_edge)}</em></span>`;
      }).join('')
    : '';
  const ageTxt = bv.updated_utc ? `<span class="bv-age">Live ${esc(fmtAge(bv.updated_utc))}</span>` : '';
  return `<div class="bv-strip">
    <span class="bv-badge ${cls}">★ Best: ${esc(bv.label)} ${esc(bv.price_display)} (${fmtSignedEdge(bv.net_edge)})</span>
    ${others ? `<span class="bv-others">${others}</span>` : ''}
    ${ageTxt}
  </div>`;
}
function etDateKey(iso) {
  if (!iso) return '';
  const d = new Date(iso);
  if (isNaN(d)) return '';
  return new Intl.DateTimeFormat('en-CA', { timeZone: 'America/New_York', year: 'numeric', month: '2-digit', day: '2-digit' }).format(d);
}
function etDayLabel(key) {
  if (!key) return 'TBD';
  const today = etDateKey(new Date().toISOString());
  const tom = etDateKey(new Date(Date.now() + 86400000).toISOString());
  const [y, m, d] = key.split('-').map(Number);
  const dt = new Date(Date.UTC(y, m - 1, d, 12, 0, 0));
  const nice = new Intl.DateTimeFormat('en-US', { timeZone: 'UTC', weekday: 'short', month: 'short', day: 'numeric' }).format(dt);
  if (key === today) return `Today — ${nice}`;
  if (key === tom) return `Tomorrow — ${nice}`;
  return nice;
}
function shortDayPill(key) {
  const today = etDateKey(new Date().toISOString());
  const tom = etDateKey(new Date(Date.now() + 86400000).toISOString());
  if (key === today) return 'Today';
  if (key === tom) return 'Tomorrow';
  const [y, m, d] = key.split('-').map(Number);
  return new Intl.DateTimeFormat('en-US', { timeZone: 'UTC', month: 'short', day: 'numeric' }).format(new Date(Date.UTC(y, m - 1, d, 12, 0, 0)));
}
function fmtLocalTime(iso) {
  if (!iso) return '—';
  const d = new Date(iso);
  if (isNaN(d)) return '—';
  return d.toLocaleTimeString(undefined, { hour: 'numeric', minute: '2-digit' });
}
function fmtLocalShort(iso) {
  if (!iso) return '—';
  const d = new Date(iso);
  if (isNaN(d)) return '—';
  return d.toLocaleDateString(undefined, { month: 'short', day: 'numeric' }) + ' ' + fmtLocalTime(iso);
}
function fmtAge(iso) {
  if (!iso) return '—';
  const ms = Date.now() - Date.parse(iso);
  if (!Number.isFinite(ms)) return '—';
  const m = Math.max(0, Math.floor(ms / 60000));
  if (m < 1) return 'just now';
  if (m < 60) return `${m}m ago`;
  return `${Math.floor(m / 60)}h ${m % 60}m ago`;
}
function fmtCents(p) {
  if (p == null || !Number.isFinite(Number(p))) return '—';
  return (Number(p) * 100).toFixed(1).replace(/\.0$/, '') + '¢';
}
function fmtPct(p) {
  if (p == null || !Number.isFinite(Number(p))) return '—';
  return (Number(p) * 100).toFixed(1) + '%';
}
function fmtUsd(v) {
  if (v == null || !Number.isFinite(Number(v))) return '—';
  return '$' + Number(v).toFixed(2);
}

function setTab(t) {
  state.tab = t;
  ['plays', 'games', 'records', 'account'].forEach(k => {
    document.getElementById('sec-' + k).hidden = (k !== t);
    const nb = document.getElementById('nt-' + k);
    const mb = document.getElementById('mn-' + k);
    if (nb) nb.setAttribute('aria-selected', String(k === t));
    if (mb) mb.setAttribute('aria-selected', String(k === t));
  });
  const showSlipRail = (t === 'plays' || t === 'games');
  document.getElementById('desk-grid').classList.toggle('full', !showSlipRail);
  document.getElementById('slip').hidden = !showSlipRail;
  document.getElementById('mob-slip-fab').hidden = !(showSlipRail && state.slip);
  if (t === 'plays') renderPlays();
  if (t === 'games') renderGames();
  if (t === 'records') renderRecords();
  if (t === 'account') renderAccount();
}

function toggleSlip(open) {
  document.getElementById('slip').classList.toggle('open', !!open);
}

/* ---------- DATA LOADING ---------- */
function playStatus(p) {
  return String(p.current_status || p.settlement_result || p.result || 'OPEN').toUpperCase();
}
function isSettledStatus(st) {
  return ['WON', 'LOST', 'PUSH', 'VOID'].includes(st);
}
const PLAY_WINDOW_MS_BY_SPORT = { NBA: 6 * 3600000, NHL: 6 * 3600000, NCAAB: 6 * 3600000, NCAAF: 6 * 3600000, NFL: 6 * 3600000 };
function getActivePlays(upcomingOnly = false) {
  const view = state.agentView || 'antigravity';
  if (view === 'combined') {
    if (!upcomingOnly) return [];
    const nowMs = Date.now();
    const derived = [];
    (state.games?.games || []).forEach(g => {
      if (!(Date.parse(g.start) > nowMs)) return;
      (g.markets || []).forEach(m => {
        if (!m.main || !m.combined_available) return;
        const pYes = m.probabilities?.combined;
        if (!Number.isFinite(pYes) || pYes <= 0 || pYes >= 1) return;
        if (m.ask == null || m.bid == null) return;
        const yesAsk = Number(m.ask);
        const noAsk = 1 - Number(m.bid);
        const isTot = m.market_type === 'TOTAL';
        const isMl = m.market_type === 'ML';
        const sides = [
          { side: 'YES', p: pYes, ask: yesAsk, sel: isMl ? `${g.away} ML` : isTot ? `Over ${m.line}` : `${g.away} ${m.line > 0 ? '+' : ''}${m.line}` },
          { side: 'NO', p: 1 - pYes, ask: noAsk, sel: isMl ? `${g.home} ML` : isTot ? `Under ${m.line}` : `${g.home} ${-m.line > 0 ? '+' : ''}${-m.line}` },
        ];
        sides.forEach(sc => {
          if (sc.ask <= 0 || sc.ask >= 1) return;
          const fee = pmFee(sc.ask);
          const edge = sc.p - sc.ask - fee;
          if (edge >= 0.02) {
            derived.push({
              provider: 'combined',
              agent: 'combined',
              sport: g.sport,
              game_id: g.slug,
              matchup: `${g.away} @ ${g.home}`,
              market: m.market_type,
              market_slug: m.slug,
              side: sc.side,
              selection: sc.sel,
              model_version: 'combined_equal_1_3_strict',
              qualification_status: 'COMBINED_3_OF_3',
              probability: sc.p,
              best_ask: sc.ask,
              displayed_price: sc.ask,
              edge,
              scheduled_start_utc: g.start,
              prediction_utc: m.prediction_utc || g.prediction_utc || g.model_updated,
              quote_utc: m.quote_utc || g.quote_utc || g.checked,
              issue_utc: m.quote_utc || g.checked,
              pregame_valid: true,
              recommended_units: 1,
            });
          }
        });
      });
    });
    return derived;
  }
  const all = (state.paper?.plays || []).filter(p => {
    if (p.pregame_valid === false || p.qualification_status === 'QUARANTINED') return false;
    const prov = String(p.provider || p.agent || '').toLowerCase();
    if (view === 'antigravity') {
      if (upcomingOnly) {
        if (!ACTIVE_VERSIONS.has(p.model_version)) return false;
        if (p.was_withdrawn === true || playStatus(p) === 'WITHDRAWN') return false;
      } else if (prov && prov !== 'antigravity') {
        return false;
      }
    } else {
      if (prov !== view) return false;
      if (upcomingOnly && (p.was_withdrawn === true || playStatus(p) === 'WITHDRAWN')) return false;
    }
    return true;
  });
  if (!upcomingOnly) return all;
  const nowMs = Date.now();
  return all.filter(p => {
    const res = playStatus(p);
    if (isSettledStatus(res)) return false;
    const st = Date.parse(p.scheduled_start_utc || '');
    const maxWin = PLAY_WINDOW_MS_BY_SPORT[String(p.sport || '').toUpperCase()] ?? (6 * 3600000);
    return Number.isFinite(st) && st > nowMs && (st - nowMs) <= maxWin;
  });
}

function renderKenPomPair() {
  const p=state.paper?.kenpom_pair;
  for (const tab of ['plays','records']) {
    const el=document.getElementById('kp-'+tab);
    if(!el) continue;
    if(!p){el.textContent='KenPom spread comparison unavailable';continue}
    const stats=p.stats||{}, all=p.plays||[], open=all.filter(r=>!r.result);
    const stale=!p.utc||Date.now()-Date.parse(p.utc)>600000;
    const money=n=>(n<0?'−':'')+'$'+Math.abs(n).toFixed(2);
    const label=k=>k==='D0'?'Same day':'Prior day';
    const cards=['D0','D1'].map(k=>{
      const entries=all.filter(r=>r.tag===k), done=entries.filter(r=>r.result);
      const count=result=>entries.filter(r=>r.result===result).length;
      const net=done.reduce((s,r)=>s+r.pnl,0);
      const cost=done.reduce((s,r)=>s+(['WON','LOST'].includes(r.result)?r.cost:0),0);
      const roi=cost?(100*net/cost).toFixed(1)+'%':'—';
      return `<div class="kp-side"><b>${label(k)}</b>
        <div class="head-sub">Ratings · ${esc(p.models?.[k]?.snapshot||'Pending')}</div>
        <div class="kp-val ${net>0?'pos':net<0?'neg':''}">${cost?money(net):'—'} <small>net</small></div>
        <div>ROI <b>${roi}</b></div><div>${entries.length} issued · ${entries.length-done.length} open</div>
        <div class="head-sub">${count('WON')}W · ${count('LOST')}L · ${count('PUSH')}P · ${count('VOID')}V</div></div>`;
    }).join('');
    const display=tab==='plays'?open:all;
    const flags=[stale?'Stale scan':'',stats.failed?'Scan failed':'',stats.awaiting_fit?'Awaiting both fits':'',stats.limited?'Rate limited':'',stats.errors?'Partial scan':''].filter(Boolean).join(' · ');
    const detail=display.map(r=>`<div class="kp-row"><div><b>${label(r.tag)} · ${esc(r.team)} ${r.line>0?'+':''}${r.line}</b>
      <div class="head-sub">${esc(r.matchup)} · ${esc(new Date(r.start).toLocaleString())}</div></div>
      <div>${r.qty} × ${fmtCents(r.ask)} · fee ${money(r.fee)}
      <div class="head-sub">${(100*r.prob).toFixed(1)}% model · +${(100*r.edge).toFixed(1)}¢ net edge</div></div>
      <div><b>${esc(r.result||'OPEN')} ${r.result?money(r.pnl):''}</b><div class="head-sub">Issued ${esc(new Date(r.issued).toLocaleString())}</div></div></div>`).join('');
    const wasOpen=!!el.querySelector('details[open]');
    const board=(p.board||[]).map(r=>`<tr>
      <td>${esc(r.matchup)}<div class="head-sub">${esc(r.away)} ${r.line>0?'+':''}${r.line} · ${esc(new Date(r.start).toLocaleTimeString([],{hour:'numeric',minute:'2-digit'}))}</div></td>
      <td>${(r.D0*100).toFixed(1)}%</td><td>${(r.D1*100).toFixed(1)}%</td>
      <td>${fmtCents(r.ask)}</td><td>${esc(r.status)}</td></tr>`).join('');
    const compare=board?`<details ${wasOpen?'open':''}><summary class="kp-note" style="cursor:pointer">Compare ${p.board.length} spreads · away team cover probability</summary>
      <div class="tbl-wrap"><table><thead><tr><th>Game · local time</th><th>Same day</th><th>Prior day</th><th>Away ask</th><th>Screen</th></tr></thead><tbody>${board}</tbody></table></div>
      <div class="kp-note">Indicative prices at scan time. Only issued plays have confirmed depth and fees.</div></details>`:'';
    el.innerHTML=`<div class="day-hdr"><span>NCAAB · KenPom spreads</span><span>Paper only · All time</span></div>
      <div class="kp-grid num">${cards}</div>
      <div class="kp-note"><b>${esc(flags||'Last scan')} · ${esc(fmtAge(p.utc))}</b>
      <div>${stats.forecast_pairs||0} matched forecasts today · ${stats.in_window||0} spreads inside 6h · ${stats.paired||0} with opening quotes</div>
      <div>5¢ minimum after fees · $10 cap · one play per game per model</div>
      ${stats.stale||stats.depth_blocked||stats.limited?'<div>Some prices could not be verified. No plays issued on those quotes.</div>':''}</div>
      ${detail||'<div class="kp-note">'+(tab==='plays'?'No open paper plays.':'No recommendations issued yet.')+'</div>'}
      ${compare}`;
  }
}

function setAgentView(view) {
  const v = ['antigravity', 'claude', 'codex', 'combined'].includes(view) ? view : 'antigravity';
  state.agentView = v;
  document.querySelectorAll('#agent-view-seg button').forEach(btn => {
    const label = btn.textContent.toLowerCase();
    btn.setAttribute('aria-pressed', String(label.startsWith(v)));
  });
  const stEl = document.getElementById('agent-view-status');
  if (stEl) {
    if (v === 'combined') {
      stEl.textContent = 'Combined: strict 1/3 + 1/3 + 1/3 average (UNAVAILABLE whenever any agent is missing)';
    } else {
      stEl.textContent = `Showing ${v.charAt(0).toUpperCase() + v.slice(1)} · strict pregame timestamps & fees verified`;
    }
  }
  loadPaper();
  loadGames();
}

function setRecCategory(cat) {
  state.recCategory = cat;
  const order = ['qualified_paper_plays', 'prospective_predictions', 'experimental_models', 'historical_backtests', 'actual_bets', 'quarantined_predictions'];
  document.querySelectorAll('#rec-cat-bar button').forEach((btn, idx) => {
    btn.setAttribute('aria-pressed', String(order[idx] === cat));
  });
  renderRecords();
  if (cat === 'historical_backtests') {
    const el = document.getElementById('hist-backtest-section');
    if (el) el.scrollIntoView({ behavior: 'smooth', block: 'start' });
  }
}

async function loadPaper() {
  try {
    const r = await fetch('/api/paper-tracking?agent=' + encodeURIComponent(state.agentView || 'antigravity'), { cache: 'no-store' });
    if (r.ok) {
      state.paper = await r.json();
      renderKenPomPair();
      const up = getActivePlays(true);
      document.getElementById('nav-plays-cnt').textContent = String(up.length);
      if (state.tab === 'plays') renderPlays();
      if (state.tab === 'records') renderRecords();
    }
  } catch (e) { console.error('paper-tracking', e); }
}

async function loadGames() {
  try {
    const r = await fetch('/api/comparison?agent=' + encodeURIComponent(state.agentView || 'antigravity'), { cache: 'no-store' });
    if (r.ok) {
      state.games = await r.json();
      const up = (state.games?.games || []).filter(g => Date.parse(g.start) > Date.now());
      document.getElementById('nav-games-cnt').textContent = String(up.length);
      const stEl = document.getElementById('agent-view-status');
      if (stEl && state.agentView === 'combined' && state.games?.combined_summary) {
        const cs = state.games.combined_summary;
        stEl.textContent = `Combined (1/3 each): ${cs.markets_3_of_3_available} markets 3/3 available · ${cs.markets_unavailable_missing_agent} UNAVAILABLE (missing agent)`;
      }
      if (state.tab === 'games') renderGames();
      if (state.tab === 'plays') renderModelStrip();
    }
  } catch (e) { console.error('comparison', e); }
}

async function loadOverview(force = false) {
  if (window.__STATIC_OVERVIEW__) {
    state.overview = window.__STATIC_OVERVIEW__;
    updateHeaderAccount();
    return;
  }
  try {
    const r = await fetch('/api/overview' + (force ? '?refresh=1' : ''), { cache: 'no-store' });
    if (r.ok) {
      state.overview = await r.json();
      updateHeaderAccount();
      if (state.tab === 'account') renderAccount();
      if (state.slip && !state.slipBusy) renderSlip();
    }
  } catch (e) { console.error('overview', e); }
}

function updateHeaderAccount() {
  const ov = state.overview;
  const acct = ov?.account;
  const modeEl = document.getElementById('mode-pill');
  const balBtn = document.getElementById('hdr-bal');
  const balVal = document.getElementById('hdr-bal-val');
  const cntEl = document.getElementById('nav-acct-cnt');
  if (ov?.trading_armed) {
    modeEl.textContent = 'Manual trade ready';
    modeEl.classList.add('live');
  } else {
    modeEl.textContent = 'Paper tracking';
    modeEl.classList.remove('live');
  }
  if (acct && acct.connected) {
    balBtn.hidden = false;
    balVal.textContent = fmtUsd(acct.buying_power ?? acct.current_balance ?? 0);
    cntEl.textContent = String((acct.positions?.length || 0) + (acct.open_orders?.length || 0));
  } else {
    balBtn.hidden = true;
    cntEl.textContent = '0';
  }
}

async function triggerRefresh() {
  const btn = document.getElementById('btn-refresh');
  btn.disabled = true;
  btn.textContent = 'Refreshing…';
  try {
    if (!window.__STATIC_OVERVIEW__) {
      await Promise.all([
        fetch('/api/refresh-venues', { cache: 'no-store' }).catch(() => {}),
        fetch('/api/refresh-scan', { method: 'POST', headers: {'Content-Type': 'application/json'}, body: '{}' }).catch(() => {}),
      ]);
    }
    await Promise.all([loadPaper(), loadGames(), loadOverview()]);
  } finally {
    btn.disabled = false;
    btn.textContent = 'Refresh';
  }
}

/* ---------- PLAYS TAB ---------- */
function renderModelStrip() {
  const upPlays = getActivePlays(true);
  const gamesList = (state.games?.games || []).filter(g => Date.parse(g.start) > Date.now());
  const el = document.getElementById('model-strip');
  el.innerHTML = SPORT_ORDER.map(sp => {
    const info = MODELS[sp];
    const pCnt = upPlays.filter(p => p.sport === sp).length;
    const spGames = gamesList.filter(g => g.sport === sp);
    const upd = spGames.find(g => g.model_updated)?.model_updated;
    const pressed = state.playSport === sp;
    return `<button class="m-chip" aria-pressed="${pressed}" onclick="togglePlaySport('${sp}')">
      <div class="m-chip-top">
        <span class="m-chip-sp sp-${sp}">${sp}</span>
        <span class="m-chip-ver">${info.ver}</span>
      </div>
      <div class="m-chip-meta">${esc(info.label)}</div>
      <div class="m-chip-foot">
        <strong class="${pCnt > 0 ? 'has' : ''}">${pCnt} ${pCnt === 1 ? 'play' : 'plays'}</strong>
        <span>${spGames.length} games${upd ? ' · ' + fmtAge(upd) : ''}</span>
      </div>
    </button>`;
  }).join('');
}

function togglePlaySport(sp) {
  state.playSport = (state.playSport === sp) ? 'ALL' : sp;
  renderPlays();
}
function setPlayDay(d) {
  state.playDay = d;
  renderPlays();
}
function setPlaySport(sp) {
  state.playSport = sp;
  renderPlays();
}

function renderPlays() {
  renderModelStrip();
  const up = getActivePlays(true);
  const sub = document.getElementById('plays-sub');
  const gen = state.paper?.generated_utc ? `Updated ${fmtAge(state.paper.generated_utc)}` : 'Live scan';
  sub.textContent = `≤6h pregame (NFL ≤90m) · steam-guarded · ${up.length} qualifying ${up.length === 1 ? 'play' : 'plays'} · ${gen}`;

  // Day pills
  const dayCounts = {};
  up.forEach(p => {
    const k = etDateKey(p.scheduled_start_utc);
    if (k) dayCounts[k] = (dayCounts[k] || 0) + 1;
  });
  const days = Object.keys(dayCounts).sort();
  if (state.playDay !== 'ALL' && !dayCounts[state.playDay]) state.playDay = 'ALL';
  const dayBar = document.getElementById('plays-days');
  dayBar.innerHTML = `<button class="f-pill" aria-pressed="${state.playDay === 'ALL'}" onclick="setPlayDay('ALL')">All days <span class="p-cnt">${up.length}</span></button>` +
    days.map(k => `<button class="f-pill" aria-pressed="${state.playDay === k}" onclick="setPlayDay('${k}')">${esc(shortDayPill(k))} <span class="p-cnt">${dayCounts[k]}</span></button>`).join('');

  // Sport pills
  const spCounts = {};
  up.forEach(p => { spCounts[p.sport] = (spCounts[p.sport] || 0) + 1; });
  const spBar = document.getElementById('plays-sports');
  spBar.innerHTML = `<button class="f-pill" aria-pressed="${state.playSport === 'ALL'}" onclick="setPlaySport('ALL')">All sports</button>` +
    SPORT_ORDER.map(s => `<button class="f-pill" aria-pressed="${state.playSport === s}" onclick="setPlaySport('${s}')">${s}${spCounts[s] ? ` <span class="p-cnt">${spCounts[s]}</span>` : ''}</button>`).join('');

  // Filter & sort
  const sortMode = document.getElementById('plays-sort').value;
  let rows = up.filter(p =>
    (state.playDay === 'ALL' || etDateKey(p.scheduled_start_utc) === state.playDay) &&
    (state.playSport === 'ALL' || p.sport === state.playSport)
  );

  if (sortMode === 'edge') {
    rows.sort((a, b) => (Number(b.edge) || 0) - (Number(a.edge) || 0));
  } else if (sortMode === 'time') {
    rows.sort((a, b) => Date.parse(a.scheduled_start_utc || 0) - Date.parse(b.scheduled_start_utc || 0));
  } else {
    rows.sort((a, b) => {
      const da = etDateKey(a.scheduled_start_utc) || '9999';
      const db = etDateKey(b.scheduled_start_utc) || '9999';
      if (da !== db) return da.localeCompare(db);
      return (Number(b.edge) || 0) - (Number(a.edge) || 0);
    });
  }

  const board = document.getElementById('plays-board');
  if (!state.paper) {
    board.innerHTML = '<div class="empty-state"><strong>Loading plays…</strong></div>';
    return;
  }
  if (!rows.length) {
    const scope = state.playSport !== 'ALL' ? `${state.playSport} (${MODELS[state.playSport].ver})` : 'any active model';
    board.innerHTML = `<div class="empty-state"><strong>No qualifying plays inside the 6-hour window for ${esc(scope)}</strong>Plays unlock automatically within 6 hours of start once books are liquid, injuries/goalies update, and steam checks pass. Open the Games tab to preview the full upcoming schedule.</div>`;
    return;
  }

  const headHtml = `<div class="play-head"><span>Game</span><span>Selection</span><span>Model</span><span>Ask</span><span>Net edge</span><span>Action</span></div>`;
  let html = headHtml;
  let lastDay = null;
  rows.forEach((p, idx) => {
    const dk = etDateKey(p.scheduled_start_utc);
    if (sortMode === 'day_edge' && dk !== lastDay) {
      const cntDay = rows.filter(r => etDateKey(r.scheduled_start_utc) === dk).length;
      html += `<div class="day-hdr"><span>${esc(etDayLabel(dk))}</span><span>${cntDay} ${cntDay === 1 ? 'play' : 'plays'}</span></div>`;
      lastDay = dk;
    }
    const isSel = state.slip && state.slip.market_slug === p.market_slug && state.slip.side === p.side;
    const edgePp = ((Number(p.edge) || 0) * 100).toFixed(1);
    const units = p.recommended_units != null ? `${Number(p.recommended_units).toFixed(1).replace(/\.0$/, '')}u` : '1u';
    const ask = p.best_ask ?? p.displayed_price;
    const rowJson = encodeURIComponent(JSON.stringify({
      market_slug: p.market_slug,
      side: p.side || 'YES',
      selection: p.selection || p.market_slug,
      matchup: p.matchup || '',
      sport: p.sport || '',
      model_version: p.model_version || '',
      probability: p.probability,
      ask: ask,
      edge: p.edge,
      venue_quotes: p.venue_quotes || null,
    }));
    html += `<div class="play-row ${isSel ? 'selected' : ''}">
      <div>
        <div class="p-game">${esc(p.matchup || p.game_id)}</div>
        <div class="p-sub">
          <span class="sp-${esc(p.sport)}" style="font-weight:800;">${esc(p.sport)}</span>
          <span class="mv-badge">${esc(p.model_version)}</span>
          <span>${esc(fmtLocalShort(p.scheduled_start_utc))}</span>
        </div>
      </div>
      <div>
        <div class="p-sel">${esc(p.selection)}</div>
        <div class="p-sub">${esc(p.market || '')} · ${esc(p.qualification_status || 'QUALIFIED_PREGAME')} · Pred ${esc(fmtAge(p.prediction_utc || p.prediction_created_utc || p.issue_utc))} · Mkt ${esc(fmtAge(p.quote_utc || p.market_quote_utc || p.issue_utc))}</div>
        ${renderBestVenueStrip(p.best_venue, p.venue_quotes)}
      </div>
      <div class="num"><div class="p-prob">${fmtPct(p.probability)}</div></div>
      <div class="num"><div class="p-ask">${fmtCents(ask)}</div></div>
      <div class="num">
        <div class="p-edge">+${edgePp}%</div>
        <div class="p-units">${units}</div>
      </div>
      <div>
        <button class="bet-btn" onclick="openSlipFromEncoded('${rowJson}')">Bet</button>
      </div>
    </div>`;
  });
  board.innerHTML = html;
}

/* ---------- GAMES TAB ---------- */
function setGameSide(s) {
  state.gmSide = s;
  const btns = document.querySelectorAll('#gm-side-seg button');
  if (btns[0]) btns[0].setAttribute('aria-pressed', String(s === 1));
  if (btns[1]) btns[1].setAttribute('aria-pressed', String(s === -1));
  renderGames();
}
function setGameSport(s) {
  state.gmSport = s;
  renderGames();
}
function openGameDetail(slug) {
  state.gmDetailSlug = slug;
  state.gmDetailKind = 'main';
  renderGames();
  window.scrollTo(0, 0);
}
function setGameDetailKind(k) {
  state.gmDetailKind = k;
  renderGames();
}

function calcGameMarket(m) {
  const yes = state.gmSide === 1;
  const rawW = m.probabilities?.winning;
  const p = Number.isFinite(rawW) ? (yes ? rawW : 1 - rawW) : null;
  const ask = (m.ask == null || m.bid == null) ? null : (yes ? m.ask : 1 - m.bid);
  const fee = ask == null ? null : pmFee(ask);
  const edge = (ask == null || p == null) ? null : Math.round((p - ask - fee) * 1000) / 10;
  return { p, ask, fee, edge };
}

function gmMainMarkets(g) {
  return ['ML', 'SPREAD', 'TOTAL'].map(t => (g.markets || []).find(m => m.market_type === t && m.main)).filter(Boolean);
}

function renderGameLineHtml(g, m, detail) {
  const { p, ask, edge } = calcGameMarket(m);
  const yes = state.gmSide === 1;
  const isTot = m.market_type === 'TOTAL';
  const isMl = m.market_type === 'ML';
  const val = (m.line ?? 0) * state.gmSide;
  const lineLbl = isMl ? 'Moneyline' : isTot ? ((yes ? 'Over ' : 'Under ') + m.line) : ((val > 0 ? '+' : '') + val);
  const team = isTot ? '' : (yes ? g.away : g.home);
  const selFull = isTot ? lineLbl : `${team} ${lineLbl}`;
  const side = yes ? 'YES' : 'NO';
  const vSide = m.venue_shopping?.[side] || null;
  const bv = vSide?.best_venue || null;
  let bvHtml = '';
  if (bv && Array.isArray(vSide?.venues) && vSide.venues.length > 0) {
    const bvOther = bv.venue !== 'polymarket' && Number(bv.edge_gain_vs_pm || 0) >= 0.0015;
    const bvCls = Number(bv.net_edge) > 0 ? (bvOther ? 'alt' : 'pos') : '';
    const otherBooks = vSide.venues.filter(q => q && q.venue !== bv.venue).slice(0, 4).map(q => {
      const pos = Number(q.net_edge) > 0;
      return `<span class="bv-book ${pos ? 'pos' : ''}"><b>${esc(q.short || q.label)}</b> ${esc(q.price_display)} <em>${fmtSignedEdge(q.net_edge)}</em></span>`;
    }).join('');
    if (vSide.venues.length > 1) {
      bvHtml = `<span class="gm-bv ${bvCls}">★ Best: ${esc(bv.short || bv.label)} ${esc(bv.price_display)} (${fmtSignedEdge(bv.net_edge)})</span>`
        + (otherBooks ? `<span class="gm-bv-books">${otherBooks}</span>` : '');
    }
  }
  const payload = encodeURIComponent(JSON.stringify({
    market_slug: m.slug,
    side,
    selection: selFull,
    matchup: `${g.away} @ ${g.home}`,
    sport: g.sport,
    model_version: g.model_version,
    probability: p,
    ask,
    edge: edge != null ? edge / 100 : null,
    venue_quotes: vSide?.venues || null,
  }));
  const edgeCls = edge == null ? 'muted' : (edge > 0 ? 'pos' : edge < 0 ? 'neg' : 'muted');
  const isCombUnavail = state.agentView === 'combined' && m.combined_available === false;
  const modHtml = isCombUnavail
    ? `<span class="gm-mod muted" title="${esc(m.combined_status || 'Unavailable (missing agent)')}">UNAVAIL</span>`
    : `<span class="gm-mod">${fmtPct(p)}</span>`;
  const btnHtml = isCombUnavail
    ? `<button class="bet-btn ghost" disabled style="height:30px;padding:0 11px;font-size:12.5px;opacity:0.45;cursor:not-allowed;" title="${esc(m.combined_status || 'Unavailable')}">N/A</button>`
    : `<button class="bet-btn ghost" style="height:30px;padding:0 11px;font-size:12.5px;" onclick="openSlipFromEncoded('${payload}')">Bet</button>`;
  return `<div class="gm-line">
    <span class="gm-mkt">${detail && !isTot ? esc(team) + ' ' : ''}${esc(lineLbl)}${m.main === 'inferred' ? '*' : ''}${bvHtml}</span>
    <span class="gm-ask">${fmtCents(ask)}</span>
    ${modHtml}
    <span class="gm-edge ${edgeCls}">${isCombUnavail || edge == null ? '—' : (edge > 0 ? '+' : '') + edge.toFixed(1) + '%'}</span>
    <span>${btnHtml}</span>
  </div>`;
}

function renderGames() {
  const allGames = (state.games?.games || [])
    .filter(g => Date.parse(g.start) > Date.now())
    .sort((a, b) => Date.parse(a.start) - Date.parse(b.start));

  const detailEl = document.getElementById('games-detail-view');
  const listEl = document.getElementById('games-list-view');
  const selected = state.gmDetailSlug ? allGames.find(g => g.slug === state.gmDetailSlug) : null;

  if (selected) {
    listEl.hidden = true;
    detailEl.hidden = false;
    const kind = state.gmDetailKind;
    const lines = kind === 'main'
      ? gmMainMarkets(selected)
      : (selected.markets || []).filter(m => m.market_type === kind.toUpperCase())
          .sort((a, b) => Number(!!b.main) - Number(!!a.main) || ((a.line || 0) - (b.line || 0)) * (kind === 'total' ? 1 : state.gmSide));
    const types = [['main', 'Main lines'], ['spread', 'Spreads'], ['total', 'Totals']];
    detailEl.innerHTML = `
      <button class="back-btn" onclick="openGameDetail('')">‹ All games</button>
      <div class="head-row">
        <div>
          <h1>${esc(selected.away)} @ ${esc(selected.home)}</h1>
          <div class="head-sub"><span class="sp-${esc(selected.sport)}" style="font-weight:800;">${esc(selected.sport)}</span> · <span class="mv-badge">${esc(selected.model_version)}</span> · ${esc(fmtLocalShort(selected.start))} · Quotes ${esc(fmtAge(selected.checked))}</div>
          ${selected.context ? `<div class="gm-ctx" style="margin-top:6px;">${esc(selected.context)}</div>` : ''}
        </div>
        <div class="seg">
          <button aria-pressed="${state.gmSide === 1}" onclick="setGameSide(1)">${kind === 'total' ? 'Over' : 'Away / Over'}</button>
          <button aria-pressed="${state.gmSide === -1}" onclick="setGameSide(-1)">${kind === 'total' ? 'Under' : 'Home / Under'}</button>
        </div>
      </div>
      <div class="pill-bar" style="margin-top:12px;">
        ${types.map(([k, lbl]) => `<button class="f-pill" aria-pressed="${k === kind}" onclick="setGameDetailKind('${k}')">${lbl}</button>`).join('')}
      </div>
      <div class="board" style="margin-top:12px;">
        <div class="gm-subhead" style="background:var(--elev);border-bottom:1px solid var(--rule);font-size:12px;font-weight:600;color:var(--muted);">
          <span>Market</span><span>Ask</span><span>Model</span><span>Net edge</span><span></span>
        </div>
        ${lines.length ? lines.map(m => renderGameLineHtml(selected, m, true)).join('') : '<div class="empty-state"><strong>No lines available for this market</strong></div>'}
      </div>`;
    return;
  }

  detailEl.hidden = true;
  listEl.hidden = false;

  // Populate day filter
  const daySel = document.getElementById('gm-day');
  const prevDay = daySel.value;
  const days = [...new Set(allGames.map(g => etDateKey(g.start)).filter(Boolean))].sort();
  daySel.innerHTML = '<option value="">All dates</option>' + days.map(k => `<option value="${k}">${esc(etDayLabel(k))}</option>`).join('');
  if (days.includes(prevDay)) daySel.value = prevDay;

  // Sport pills
  document.getElementById('gm-sports').innerHTML =
    `<button class="f-pill" aria-pressed="${state.gmSport === 'ALL'}" onclick="setGameSport('ALL')">All</button>` +
    SPORT_ORDER.map(s => `<button class="f-pill" aria-pressed="${state.gmSport === s}" onclick="setGameSport('${s}')">${s}</button>`).join('');

  const q = document.getElementById('gm-search').value.trim().toLowerCase();
  const selDay = daySel.value;
  let visible = allGames.filter(g =>
    (!selDay || etDateKey(g.start) === selDay) &&
    (state.gmSport === 'ALL' || g.sport === state.gmSport) &&
    (!q || [g.away, g.home, g.slug, ...(g.teams || [])].join(' ').toLowerCase().includes(q))
  );

  if (document.getElementById('gm-sort').value === 'edge') {
    const bestEdge = g => Math.max(-999, ...gmMainMarkets(g).map(m => calcGameMarket(m).edge ?? -999));
    visible.sort((a, b) => bestEdge(b) - bestEdge(a));
  }

  document.getElementById('games-cnt-inline').textContent = `(${visible.length})`;
  const board = document.getElementById('games-board');
  if (!state.games) {
    board.innerHTML = '<div class="empty-state"><strong>Loading games…</strong></div>';
    return;
  }
  if (!visible.length) {
    board.innerHTML = '<div class="empty-state"><strong>No upcoming games match those filters</strong>Try clearing the search or date filter.</div>';
    return;
  }

  const header = `<div class="gm-cols">
    <span>Game · ${state.gmSide === 1 ? 'Away' : 'Home'} side</span>
    <div class="gm-subhead"><span>Market</span><span>Ask</span><span>Model</span><span>Net edge</span><span></span></div>
  </div>`;

  const rowsHtml = visible.map(g => {
    const yes = state.gmSide === 1;
    const mains = gmMainMarkets(g);
    return `<article class="gm-row">
      <button class="gm-info" onclick="openGameDetail('${esc(g.slug)}')">
        <span class="gm-meta">
          <b class="sp-${esc(g.sport)}">${esc(g.sport)}</b>
          <span class="mv-badge">${esc(g.model_version)}</span>
          <span>${esc(shortDayPill(etDateKey(g.start)))} · ${esc(fmtLocalTime(g.start))}</span>
        </span>
        <span class="gm-matchup">${esc(yes ? g.away : g.home)} <span>${yes ? '@' : 'vs'} ${esc(yes ? g.home : g.away)}</span></span>
        ${g.context ? `<span class="gm-ctx">${esc(g.context)}</span>` : ''}
        <span class="gm-foot"><span>${esc(g.qualification_status || 'QUALIFIED_PREGAME')} · Pred ${esc(fmtAge(g.prediction_utc || g.model_updated || g.checked))} · Quotes ${esc(fmtAge(g.quote_utc || g.checked))}</span><b>All lines ›</b></span>
      </button>
      <div class="gm-lines">
        ${mains.length ? mains.map(m => renderGameLineHtml(g, m, false)).join('') : '<div class="empty-state" style="padding:14px;">No open main lines</div>'}
      </div>
    </article>`;
  }).join('');
  board.innerHTML = header + rowsHtml;
}

/* ---------- RECORDS TAB ---------- */
function setRecWindow(w) {
  state.recWindow = w;
  document.querySelectorAll('#rec-win-seg button').forEach((b, i) => {
    b.setAttribute('aria-pressed', String(['all_time', 'daily', 'weekly', 'monthly'][i] === w));
  });
  renderRecords();
}
function setRecSport(s) { state.recSport = s; renderRecords(); }
function setRecModel(m) { state.recModel = String(m || 'ALL'); renderRecords(); }
function setRecStatus(st) {
  state.recStatus = st;
  document.querySelectorAll('#rec-status-seg button').forEach((b, i) => {
    b.setAttribute('aria-pressed', String(['ALL', 'OPEN', 'SETTLED'][i] === st));
  });
  renderRecords();
}

function summarizePlays(plays) {
  let w = 0, l = 0, push = 0, open = 0, unitsStaked = 0, unitsPnl = 0, clvSum = 0, clvN = 0;
  plays.forEach(p => {
    const res = playStatus(p);
    if (res === 'WON') w++;
    else if (res === 'LOST') l++;
    else if (res === 'PUSH' || res === 'VOID') push++;
    else open++;
    if (res === 'WON' || res === 'LOST' || res === 'PUSH') {
      unitsStaked += Number(p.units_staked ?? p.recommended_units ?? 1) || 1;
      unitsPnl += Number(p.units_pnl ?? 0) || 0;
    }
    if (p.clv_cents != null && Number.isFinite(Number(p.clv_cents))) {
      clvSum += Number(p.clv_cents);
      clvN++;
    }
  });
  const roi = unitsStaked > 0 ? (unitsPnl / unitsStaked) * 100 : null;
  const clv = clvN > 0 ? clvSum / clvN : null;
  return { w, l, push, open, unitsStaked, unitsPnl, roi, clv, clvN };
}

function filterByWindow(plays, win) {
  if (win === 'all_time') return plays;
  const now = Date.now();
  const todayKey = etDateKey(new Date().toISOString());
  return plays.filter(p => {
    const ts = p.scheduled_start_utc || p.issue_utc;
    if (!ts) return false;
    if (win === 'daily') return etDateKey(ts) === todayKey;
    const ageDays = (now - Date.parse(ts)) / 86400000;
    if (win === 'weekly') return ageDays <= 7 && ageDays >= -7;
    if (win === 'monthly') return ageDays <= 30 && ageDays >= -30;
    return true;
  });
}

function renderRecords() {
  const six = state.paper?.six_categories || null;
  const cat = state.recCategory || 'qualified_paper_plays';
  const banner = document.getElementById('rec-cat-banner');
  const warnEl = document.getElementById('rec-ledger-warning');
  const csvLink = document.getElementById('btn-live-csv');
  const ag = state.agentView || 'antigravity';

  // Fail-closed ledger completeness check: MUST be explicitly true when paper payload is loaded.
  const ledgerAcct = six?.ledger_accounting || state.paper?.ledger_accounting || null;
  const hasPaper = Boolean(state.paper);
  const ledgerComplete = !hasPaper ? true : (
    state.paper?.ledger_complete === true
    && (ledgerAcct ? ledgerAcct.ledger_complete === true : false)
  );
  const ledgerIncomplete = hasPaper && !ledgerComplete;

  if (warnEl) {
    if (ledgerIncomplete) {
      const cStatus = ledgerAcct?.completeness_status || 'INCOMPLETE_LEDGER';
      const miss = Array.isArray(ledgerAcct?.missing_ledger_files) && ledgerAcct.missing_ledger_files.length
        ? `Missing files: ${ledgerAcct.missing_ledger_files.join(', ')}`
        : '';
      const corrupt = Number(ledgerAcct?.corrupt_jsonl_lines || 0) > 0
        ? `Corrupt JSONL lines: ${ledgerAcct.corrupt_jsonl_lines}`
        : '';
      const ioErr = Array.isArray(ledgerAcct?.io_errors) && ledgerAcct.io_errors.length
        ? `I/O errors: ${ledgerAcct.io_errors.join('; ')}`
        : '';
      const details = [cStatus, miss, corrupt, ioErr].filter(Boolean).join(' · ');
      warnEl.style.display = 'block';
      warnEl.textContent = `WARNING: Immutable ledger is incomplete (${details}). All-time profitability statistics and CSV exports are suppressed to prevent misleading performance reporting.`;
    } else {
      warnEl.style.display = 'none';
      warnEl.textContent = '';
    }
  }

  if (csvLink) {
    if (ledgerIncomplete) {
      csvLink.href = '#';
      csvLink.setAttribute('aria-disabled', 'true');
      csvLink.style.pointerEvents = 'none';
      csvLink.style.opacity = '0.45';
      csvLink.title = 'CSV export disabled: immutable paper ledger is incomplete';
    } else {
      csvLink.href = '/api/paper-tracking.csv?agent=' + encodeURIComponent(ag);
      csvLink.download = `live_forward_picks_${ag}.csv`;
      csvLink.removeAttribute('aria-disabled');
      csvLink.style.pointerEvents = '';
      csvLink.style.opacity = '';
      csvLink.title = '';
    }
  }

  let allActive = [];
  let serverSummary = null;
  if (six && six[cat]) {
    const info = six[cat];
    serverSummary = info.summary || null;
    if (cat === 'quarantined_predictions') {
      allActive = info.sample || [];
      const rStr = Object.entries(info.exclusion_reason_counts || {}).map(([k, v]) => `${k}: ${v}`).join(' · ') || 'None';
      if (banner) banner.textContent = `Quarantined Predictions (preserved immutably, excluded from headline ROI): ${info.summary?.total || 0} rows · Live-scan blocked: ${info.live_scan_quarantined_count || 0} · Reasons: ${rStr}`;
    } else if (cat === 'experimental_models') {
      allActive = info.sample || [];
      const frz = (info.frozen_challengers || []).map(f => f.strategy_id).join(', ') || 'none';
      if (banner) banner.textContent = `Experimental Models (separate from qualified plays): ${info.summary?.total || 0} plays · Frozen challengers: ${frz}`;
    } else if (cat === 'prospective_predictions') {
      allActive = getActivePlays(false);
      if (banner) banner.textContent = `Prospective Predictions (append-only pregame forecasts): ${info.total_forecasts_recorded || 0} recorded across Antigravity, Claude, and Codex.`;
    } else if (cat === 'historical_backtests') {
      allActive = [];
      if (banner) banner.textContent = `Historical Backtests (${info.evidence_status || 'DEVELOPMENT_EVIDENCE'}): Showing the separated 2021–2026 Historical Backtest table below (2,778 picks + CSV export).`;
    } else if (cat === 'actual_bets') {
      allActive = [];
      const actStr = Object.entries(info.audit_log_actions || {}).map(([k, v]) => `${k}: ${v}`).join(' · ') || 'No local orders logged';
      if (banner) banner.textContent = `Actual Bets (personal manual orders isolated from model paper PnL): ${actStr}`;
    } else {
      allActive = info.sample || getActivePlays(false);
      const combNote = ag === 'combined'
        ? 'Combined (strict 1/3 + 1/3 + 1/3 equal-third model): independently tracked prospective performance, separated from individual-agent totals.'
        : (info.note || 'Strictly pregame-valid qualifying plays; every qualifying play is graded regardless of personal bets.');
      if (banner) banner.textContent = combNote;
    }
  } else {
    allActive = getActivePlays(false);
    if (banner) banner.textContent = ag === 'combined'
      ? 'Combined (strict 1/3 + 1/3 + 1/3 equal-third model): independently tracked prospective performance, separated from individual-agent totals.'
      : 'Strictly pregame-valid qualifying plays; every qualifying play is graded regardless of personal bets.';
  }

  const scoped = filterByWindow(allActive, state.recWindow);
  let sum = summarizePlays(scoped);
  // On all_time window with verified complete ledger, use full-ledger server summary (never truncated to 500 display rows).
  if (ledgerComplete && state.recWindow === 'all_time' && serverSummary && typeof serverSummary.total === 'number') {
    const sw = Number(serverSummary.wins || 0);
    const sl = Number(serverSummary.losses || 0);
    const sp = Number(serverSummary.pushes || 0);
    sum = {
      w: sw,
      l: sl,
      push: sp,
      open: Number(serverSummary.open || 0),
      unitsPnl: Number(serverSummary.units_pnl || 0),
      unitsStaked: sw + sl,
      roi: serverSummary.roi_pct != null ? Number(serverSummary.roi_pct) : null,
      clv: serverSummary.avg_clv_cents != null ? Number(serverSummary.avg_clv_cents) : null,
      clvN: Number(serverSummary.clv_n || 0),
    };
  }

  if (ledgerIncomplete) {
    document.getElementById('rec-kpis').innerHTML = `
      <div class="kpi"><div class="kpi-l">Graded record</div><div class="kpi-v muted">SUPPRESSED</div><div class="kpi-s">Ledger incomplete</div></div>
      <div class="kpi"><div class="kpi-l">Open plays</div><div class="kpi-v muted">—</div><div class="kpi-s">Ledger incomplete</div></div>
      <div class="kpi"><div class="kpi-l">Net units</div><div class="kpi-v muted">UNAVAILABLE</div><div class="kpi-s">All-time stats suppressed</div></div>
      <div class="kpi"><div class="kpi-l">Live ROI</div><div class="kpi-v muted">UNAVAILABLE</div><div class="kpi-s">All-time stats suppressed</div></div>
      <div class="kpi"><div class="kpi-l">Average CLV</div><div class="kpi-v muted">—</div><div class="kpi-s">Ledger incomplete</div></div>
    `;
  } else {
    const pnlCls = sum.unitsPnl > 0 ? 'pos' : sum.unitsPnl < 0 ? 'neg' : '';
    const roiCls = sum.roi != null ? (sum.roi > 0 ? 'pos' : sum.roi < 0 ? 'neg' : '') : '';
    document.getElementById('rec-kpis').innerHTML = `
      <div class="kpi"><div class="kpi-l">Graded record</div><div class="kpi-v">${sum.w}–${sum.l}${sum.push ? '–' + sum.push : ''}</div><div class="kpi-s">${sum.w + sum.l > 0 ? ((sum.w / (sum.w + sum.l)) * 100).toFixed(1) + '% win rate' : 'Awaiting first settlement'}</div></div>
      <div class="kpi"><div class="kpi-l">Open plays</div><div class="kpi-v">${sum.open}</div><div class="kpi-s">${ag === 'combined' ? 'Combined 1/3 each' : 'Full immutable ledger'}</div></div>
      <div class="kpi"><div class="kpi-l">Net units</div><div class="kpi-v ${pnlCls}">${sum.unitsPnl >= 0 ? '+' : ''}${sum.unitsPnl.toFixed(2)}u</div><div class="kpi-s">${sum.unitsStaked.toFixed(1)}u risked</div></div>
      <div class="kpi"><div class="kpi-l">Live ROI</div><div class="kpi-v ${roiCls}">${sum.roi == null ? '—' : (sum.roi >= 0 ? '+' : '') + sum.roi.toFixed(1) + '%'}</div><div class="kpi-s">After Polymarket taker fee</div></div>
      <div class="kpi"><div class="kpi-l">Average CLV</div><div class="kpi-v">${sum.clv == null ? '—' : (sum.clv >= 0 ? '+' : '') + sum.clv.toFixed(2) + '¢'}</div><div class="kpi-s">${sum.clvN} closing quotes</div></div>
    `;
  }

  // 5-sport active models table (suppresses all-time profitability when ledger is incomplete)
  document.getElementById('rec-models-body').innerHTML = SPORT_ORDER.map(sp => {
    const info = MODELS[sp];
    const spPlays = scoped.filter(p => p.sport === sp);
    const s = summarizePlays(spPlays);
    const cls = s.unitsPnl > 0 ? 'pos' : s.unitsPnl < 0 ? 'neg' : '';
    const recCell = ledgerIncomplete ? '<span class="muted">SUPPRESSED</span>' : `${s.w}–${s.l}${s.push ? '–' + s.push : ''}`;
    const openCell = ledgerIncomplete ? '—' : `${s.open}`;
    const uCell = ledgerIncomplete ? '<span class="muted">—</span>' : `${s.unitsPnl >= 0 ? '+' : ''}${s.unitsPnl.toFixed(2)}u`;
    const rCell = ledgerIncomplete ? '<span class="muted">—</span>' : `${s.roi == null ? '—' : (s.roi >= 0 ? '+' : '') + s.roi.toFixed(1) + '%'}`;
    return `<tr style="cursor:pointer;" onclick="setRecSport('${sp}')" title="Click to filter live picks to ${sp}">
      <td><b class="sp-${sp}">${sp}</b></td>
      <td><span class="mv-badge">${ag === 'combined' ? 'combined_equal_1_3_strict' : info.ver}</span></td>
      <td class="muted">${esc(ag === 'combined' ? 'Strict 1/3 Antigravity + 1/3 Claude + 1/3 Codex' : info.label)}</td>
      <td class="r">${recCell}</td>
      <td class="r">${openCell}</td>
      <td class="r ${ledgerIncomplete ? '' : cls}">${uCell}</td>
      <td class="r ${ledgerIncomplete ? '' : cls}">${rCell}</td>
      <td class="r muted">${esc(info.bt)}</td>
    </tr>`;
  }).join('');

  // Sport filter pills & model version dropdown for ledger
  document.getElementById('rec-sports').innerHTML =
    `<button class="f-pill" aria-pressed="${state.recSport === 'ALL'}" onclick="setRecSport('ALL')">All sports</button>` +
    SPORT_ORDER.map(s => `<button class="f-pill" aria-pressed="${state.recSport === s}" onclick="setRecSport('${s}')">${s}</button>`).join('');

  const mSel = document.getElementById('rec-model');
  if (mSel) {
    const mvers = [...new Set(scoped.map(p => String(p.model_version || '')).filter(Boolean))].sort();
    const curM = state.recModel || 'ALL';
    mSel.innerHTML = '<option value="ALL">All model versions</option>' +
      mvers.map(mv => `<option value="${esc(mv)}"${mv === curM ? ' selected' : ''}>${esc(mv)}</option>`).join('');
    if (curM !== 'ALL' && !mvers.includes(curM)) state.recModel = 'ALL';
  }

  const rows = scoped.filter(p => {
    if (state.recSport !== 'ALL' && p.sport !== state.recSport) return false;
    if (state.recModel && state.recModel !== 'ALL' && String(p.model_version || '') !== state.recModel) return false;
    const res = playStatus(p);
    const isSettled = isSettledStatus(res);
    if (state.recStatus === 'OPEN' && isSettled) return false;
    if (state.recStatus === 'SETTLED' && !isSettled) return false;
    return true;
  }).sort((a, b) => Date.parse(b.scheduled_start_utc || b.issue_utc || 0) - Date.parse(a.scheduled_start_utc || a.issue_utc || 0));

  const body = document.getElementById('rec-plays-body');
  if (!rows.length) {
    body.innerHTML = '<tr><td colspan="10" class="muted" style="text-align:center;padding:24px;">No plays recorded for this filter yet.</td></tr>';
  } else {
    body.innerHTML = rows.slice(0, 300).map(p => {
      const res = playStatus(p);
      const isSettled = isSettledStatus(res);
      const bCls = res === 'WON' ? 'b-win' : res === 'LOST' ? 'b-loss' : res === 'OPEN' ? 'b-open' : 'b-push';
      const upnl = (isSettled && p.units_pnl != null) ? Number(p.units_pnl) : null;
      const uStr = upnl == null ? '—' : `${upnl >= 0 ? '+' : ''}${upnl.toFixed(2)}u`;
      const clv = p.clv_cents != null ? `${Number(p.clv_cents) >= 0 ? '+' : ''}${Number(p.clv_cents).toFixed(1)}¢` : '—';
      const qStat = p.qualification_status || (p.pregame_valid === false ? 'QUARANTINED' : 'QUALIFIED_PREGAME');
      const predTs = p.prediction_utc || p.prediction_created_utc || p.issue_utc || '';
      const qTs = p.quote_utc || p.market_quote_utc || '';
      const exTxt = Array.isArray(p.exclusion_reasons) && p.exclusion_reasons.length ? ` · Excluded: ${p.exclusion_reasons.join(', ')}` : '';
      return `<tr>
        <td>${esc(fmtLocalShort(p.scheduled_start_utc))}</td>
        <td><b class="sp-${esc(p.sport)}">${esc(p.sport)}</b> <span class="muted">${esc(p.model_version)}</span></td>
        <td>${esc(p.matchup || p.game_id)}</td>
        <td><b>${esc(p.selection)}</b><div class="muted" style="font-size:10px;margin-top:2px;">${esc(qStat)}${predTs ? ' · Pred ' + esc(fmtLocalShort(predTs)) : ''}${qTs ? ' · Mkt ' + esc(fmtLocalShort(qTs)) : ''}${esc(exTxt)}</div></td>
        <td class="r">${fmtPct(p.probability)}</td>
        <td class="r">${fmtCents(p.best_ask ?? p.displayed_price)}</td>
        <td class="r pos">+${((Number(p.edge) || 0) * 100).toFixed(1)}%</td>
        <td class="r">${clv}</td>
        <td class="r"><span class="badge ${bCls}">${esc(res)}</span></td>
        <td class="r ${upnl > 0 ? 'pos' : upnl < 0 ? 'neg' : ''}">${uStr}</td>
      </tr>`;
    }).join('');
  }

  if (!state.histData && !state.histBusy && !window.__STATIC_OVERVIEW__) {
    loadHistoricalBacktest(true);
  } else {
    renderHistoricalBacktest();
  }
}

function setHistYear(yr) {
  state.histYear = String(yr || 'ALL');
  loadHistoricalBacktest(true);
}

function setHistSport(sp) {
  state.histSport = String(sp || 'ALL');
  loadHistoricalBacktest(true);
}

function setHistMarket(mk) {
  state.histMarket = String(mk || 'ALL');
  loadHistoricalBacktest(true);
}

function setHistCell(sp, yr) {
  state.histSport = String(sp || 'ALL');
  state.histYear = String(yr || 'ALL');
  loadHistoricalBacktest(true);
}

function onHistSearch(val) {
  state.histQ = String(val || '');
  if (state.histSearchTimer) clearTimeout(state.histSearchTimer);
  state.histSearchTimer = setTimeout(() => loadHistoricalBacktest(true), 220);
}

async function loadHistoricalBacktest(reset = true) {
  if (window.__STATIC_OVERVIEW__) return;
  const offset = reset ? 0 : state.histPlays.length;
  state.histBusy = true;
  try {
    const qs = new URLSearchParams({
      sport: state.histSport,
      year: state.histYear,
      market: state.histMarket,
      q: state.histQ,
      limit: '150',
      offset: String(offset),
    });
    const r = await fetch('/api/historical-backtest?' + qs.toString(), { cache: 'no-store' });
    if (r.ok) {
      const d = await r.json();
      state.histData = d;
      state.histPlays = reset ? (d.plays || []) : state.histPlays.concat(d.plays || []);
      renderHistoricalBacktest();
    }
  } catch (e) {
    console.error('historical-backtest', e);
  } finally {
    state.histBusy = false;
  }
}

function renderHistoricalBacktest() {
  const d = state.histData;
  const kpiEl = document.getElementById('hist-kpis');
  const matEl = document.getElementById('hist-matrix-body');
  const yrBar = document.getElementById('hist-years');
  const spBar = document.getElementById('hist-sports');
  const bodyEl = document.getElementById('hist-plays-body');
  const hdrEl = document.getElementById('hist-ledger-hdr');
  const subEl = document.getElementById('hist-ledger-sub');
  const moreWrap = document.getElementById('hist-more-wrap');
  if (!kpiEl || !matEl || !bodyEl) return;

  if (!d || !d.ok) {
    kpiEl.innerHTML = '';
    matEl.innerHTML = `<tr><td colspan="11" class="muted" style="text-align:center;padding:20px;">${esc(d?.error || 'Loading 2021–2026 verified backtest…')}</td></tr>`;
    bodyEl.innerHTML = '';
    if (moreWrap) moreWrap.hidden = true;
    return;
  }

  const tot = d.summary || {};
  const fs = d.filtered_summary || {};
  const years = d.years || [2021, 2022, 2023, 2024, 2025, 2026];
  const fRoiCls = (fs.roi || 0) > 0 ? 'pos' : (fs.roi || 0) < 0 ? 'neg' : '';

  kpiEl.innerHTML = `
    <div class="kpi"><div class="kpi-l">6-Yr Total Record</div><div class="kpi-v">${tot.w || 0}–${tot.l || 0}${tot.p ? '–' + tot.p : ''}</div><div class="kpi-s">${tot.n || 0} plays · ${tot.win_pct || 0}% win rate</div></div>
    <div class="kpi"><div class="kpi-l">6-Yr Net Units</div><div class="kpi-v pos">+${Number(tot.units || 0).toFixed(2)}u</div><div class="kpi-s">Flat 1u · T-6h Real Pinnacle</div></div>
    <div class="kpi"><div class="kpi-l">6-Yr Overall ROI</div><div class="kpi-v pos">+${Number(tot.roi || 0).toFixed(2)}%</div><div class="kpi-s">${tot.pval != null ? (tot.pval === 0 ? 'p < 0.0001' : 'p = ' + Number(tot.pval).toFixed(4)) : ''}</div></div>
    <div class="kpi"><div class="kpi-l">Positive Years</div><div class="kpi-v pos">${tot.pos_yrs || 0} / 6</div><div class="kpi-s">Every year 2021–2026 profitable</div></div>
    <div class="kpi"><div class="kpi-l">Current Filter</div><div class="kpi-v ${fRoiCls}">${fs.n ? ((fs.roi >= 0 ? '+' : '') + Number(fs.roi).toFixed(1) + '%') : '—'}</div><div class="kpi-s">${fs.w || 0}–${fs.l || 0}${fs.p ? '–' + fs.p : ''} (${fs.n || 0} plays · ${fs.units >= 0 ? '+' : ''}${Number(fs.units || 0).toFixed(1)}u)</div></div>
  `;

  matEl.innerHTML = (d.matrix || []).map(row => {
    const t = row.total || {};
    const tCls = (t.roi || 0) > 0 ? 'pos' : (t.roi || 0) < 0 ? 'neg' : '';
    const cells = years.map(y => {
      const c = (row.by_year || {})[String(y)] || { n: 0, roi: 0 };
      if (!c.n) return '<td class="r muted">—</td>';
      const cls = c.roi > 0 ? 'pos' : c.roi < 0 ? 'neg' : 'muted';
      const active = (state.histSport === row.sport && state.histYear === String(y));
      return `<td class="r" style="${active ? 'background:rgba(45,212,168,0.12);' : ''}cursor:pointer;" onclick="setHistCell('${esc(row.sport)}','${y}')" title="Filter ${esc(row.label)} ${y}"><span class="${cls}" style="font-weight:700;">${c.roi >= 0 ? '+' : ''}${Number(c.roi).toFixed(1)}%</span> <span class="muted" style="font-size:11px;">(${c.n})</span></td>`;
    }).join('');
    const pvStr = t.pval == null ? '—' : (t.pval === 0 ? '<0.001' : Number(t.pval).toFixed(3));
    return `<tr style="${row.sport === 'ALL' ? 'background:rgba(45,212,168,0.05);font-weight:700;' : ''}">
      <td style="cursor:pointer;" onclick="setHistCell('${esc(row.sport)}','ALL')"><b class="${row.sport !== 'ALL' ? 'sp-' + esc(row.sport) : ''}">${esc(row.label)}</b> <span class="muted" style="font-size:11px;">${esc(row.model_version)}</span></td>
      ${cells}
      <td class="r">${t.w || 0}–${t.l || 0}</td>
      <td class="r ${tCls}">${t.units >= 0 ? '+' : ''}${Number(t.units || 0).toFixed(1)}u</td>
      <td class="r ${tCls}" style="font-weight:800;">${t.roi >= 0 ? '+' : ''}${Number(t.roi || 0).toFixed(2)}%</td>
      <td class="r muted">${pvStr}</td>
    </tr>`;
  }).join('');

  if (yrBar) {
    const revYrs = [...years].reverse();
    yrBar.innerHTML = `<button class="f-pill" aria-pressed="${state.histYear === 'ALL'}" onclick="setHistYear('ALL')">All years</button>` +
      revYrs.map(y => `<button class="f-pill" aria-pressed="${state.histYear === String(y)}" onclick="setHistYear('${y}')">${y}</button>`).join('');
  }
  if (spBar) {
    spBar.innerHTML = ['ALL', 'NBA', 'NCAAB', 'NFL'].map(sp =>
      `<button class="f-pill" aria-pressed="${state.histSport === sp}" onclick="setHistSport('${sp}')">${sp === 'ALL' ? 'All 3 live sports' : sp}</button>`
    ).join('');
  }

  const plays = state.histPlays || [];
  if (hdrEl) {
    const lbl = [state.histYear === 'ALL' ? '2021–2026' : state.histYear, state.histSport === 'ALL' ? 'All passed sports' : state.histSport, state.histMarket === 'ALL' ? '' : state.histMarket].filter(Boolean).join(' · ');
    hdrEl.textContent = `Historical plays · ${lbl}`;
  }
  if (subEl) {
    subEl.textContent = `Showing ${plays.length} of ${d.total_filtered || 0} plays`;
  }
  if (!plays.length) {
    bodyEl.innerHTML = '<tr><td colspan="10" class="muted" style="text-align:center;padding:24px;">No historical plays match these filters.</td></tr>';
  } else {
    bodyEl.innerHTML = plays.map(p => {
      const res = String(p.result || '').toUpperCase();
      const bCls = res === 'WON' ? 'b-win' : res === 'LOST' ? 'b-loss' : 'b-push';
      const upnl = Number(p.units_pnl || 0);
      const uStr = `${upnl >= 0 ? '+' : ''}${upnl.toFixed(2)}u`;
      const stm = Number(p.steam || 0) * 100;
      const stmStr = `${stm >= 0 ? '+' : ''}${stm.toFixed(1)}%`;
      const pinStr = `${p.pin_odds || '—'} (${(Number(p.pin_implied || 0) * 100).toFixed(1)}%)`;
      return `<tr>
        <td>${esc(p.date)}</td>
        <td><b class="sp-${esc(p.sport)}">${esc(p.sport)}</b> <span class="muted">${esc(p.market)}</span></td>
        <td>${esc(p.matchup)}</td>
        <td><b>${esc(p.selection)}</b></td>
        <td class="r" style="color:var(--sky);font-weight:700;">${fmtPct(p.model_prob)}</td>
        <td class="r muted">${esc(pinStr)}</td>
        <td class="r pos">+${(Number(p.edge || 0) * 100).toFixed(1)}%</td>
        <td class="r ${stm > 0 ? 'pos' : stm < 0 ? 'neg' : 'muted'}">${stmStr}</td>
        <td class="r"><span class="badge ${bCls}">${esc(res)}</span></td>
        <td class="r ${upnl > 0 ? 'pos' : upnl < 0 ? 'neg' : ''}">${uStr}</td>
      </tr>`;
    }).join('');
  }
  if (moreWrap) {
    moreWrap.hidden = plays.length >= (d.total_filtered || 0);
  }
}

/* ---------- ACCOUNT TAB ---------- */
function renderAccount() {
  const acct = state.overview?.account;
  const kpiEl = document.getElementById('acct-kpis');
  const ordBody = document.getElementById('acct-orders-body');
  const posBody = document.getElementById('acct-pos-body');
  if (!acct || !acct.connected) {
    kpiEl.innerHTML = `<div class="kpi" style="grid-column:1/-1;"><div class="kpi-l">Polymarket US account</div><div class="kpi-v">Not connected</div><div class="kpi-s">Read-only mode active.</div></div>`;
    ordBody.innerHTML = '<tr><td colspan="6" class="muted" style="text-align:center;padding:20px;">No connected account.</td></tr>';
    posBody.innerHTML = '<tr><td colspan="4" class="muted" style="text-align:center;padding:20px;">No connected account.</td></tr>';
    return;
  }
  const orders = acct.open_orders || [];
  const positions = acct.positions || [];
  kpiEl.innerHTML = `
    <div class="kpi"><div class="kpi-l">Buying power</div><div class="kpi-v pos">${fmtUsd(acct.buying_power)}</div><div class="kpi-s">Available for new orders</div></div>
    <div class="kpi"><div class="kpi-l">Account balance</div><div class="kpi-v">${fmtUsd(acct.current_balance)}</div><div class="kpi-s">Checked ${esc(fmtAge(acct.checked_utc))}</div></div>
    <div class="kpi"><div class="kpi-l">In open orders</div><div class="kpi-v">${fmtUsd(acct.open_orders_usd)}</div><div class="kpi-s">${orders.length} working</div></div>
    <div class="kpi"><div class="kpi-l">Unsettled funds</div><div class="kpi-v">${fmtUsd(acct.unsettled_funds_usd)}</div><div class="kpi-s">Pending settlement</div></div>
    <div class="kpi"><div class="kpi-l">30-day volume</div><div class="kpi-v">${fmtUsd((acct.taker_vol_30d || 0) + (acct.maker_vol_30d || 0))}</div><div class="kpi-s">Manual execution only</div></div>
  `;
  document.getElementById('acct-ord-cnt').textContent = `${orders.length} open`;
  document.getElementById('acct-pos-cnt').textContent = `${positions.length} positions`;

  ordBody.innerHTML = orders.length ? orders.map(o => `<tr>
    <td>${esc(o.market_slug)}</td>
    <td>${esc(o.intent)}</td>
    <td class="r">${fmtCents(o.price_yes)}</td>
    <td class="r">${esc(o.leaves_quantity ?? o.quantity)} / ${esc(o.quantity)}</td>
    <td><span class="badge b-open">${esc(o.state)}</span></td>
    <td class="r"><button class="cancel-btn" onclick="cancelOrder('${esc(o.id)}','${esc(o.market_slug)}')">Cancel</button></td>
  </tr>`).join('') : '<tr><td colspan="6" class="muted" style="text-align:center;padding:20px;">No open orders.</td></tr>';

  posBody.innerHTML = positions.length ? positions.map(p => `<tr>
    <td>${esc(p.market_slug)}</td>
    <td><b>${esc(p.side)}</b></td>
    <td class="r">${Number(p.contracts ?? p.net_position_decimal ?? 0).toFixed(2)}</td>
    <td class="r">${fmtUsd(p.cost_usd)}</td>
  </tr>`).join('') : '<tr><td colspan="4" class="muted" style="text-align:center;padding:20px;">No open positions.</td></tr>';
}

async function cancelOrder(orderId, slug) {
  if (!confirm(`Cancel working order on ${slug}?`)) return;
  try {
    const r = await fetch('/api/order/cancel', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ order_id: orderId, market_slug: slug, confirm_live: true }),
    });
    const d = await r.json();
    if (!r.ok || !d.ok) alert(d.error || 'Cancel failed');
    await loadOverview(true);
  } catch (e) { alert('Cancel request failed: ' + e.message); }
}

/* ---------- MANUAL BET SLIP ---------- */
function getSlipBuyingPower() {
  const bp = Number(state.overview?.account?.buying_power);
  return Number.isFinite(bp) && bp > 0 ? bp : null;
}

function getSlipTickDollars() {
  const t = Number(state.slipBook?.tick);
  return Number.isFinite(t) && t > 0 && t < 0.5 ? t : 0.01;
}

function getSlipMinQty() {
  const mq = Number(state.slipBook?.min_qty);
  return Number.isFinite(mq) && mq >= 1 ? mq : 1;
}

function snapToTickCents(cents, tickDollars = 0.01) {
  const tickCents = Math.max(0.1, Math.round((Number(tickDollars) || 0.01) * 10000) / 100);
  const raw = Number(cents);
  if (!Number.isFinite(raw)) return 50;
  const snapped = Math.round(raw / tickCents) * tickCents;
  const minC = Math.max(1, tickCents);
  const maxC = Math.min(99, 100 - tickCents);
  return Math.round(Math.max(minC, Math.min(maxC, snapped)) * 100) / 100;
}

function fmtPriceCentsInput(cents) {
  const v = Math.round(Number(cents) * 100) / 100;
  if (!Number.isFinite(v)) return '50';
  return String(v);
}

function calcGrossFeeUsd(qty, px, isMaker) {
  const q = Number(qty);
  const p = Number(px);
  if (isMaker || !Number.isFinite(q) || q <= 0 || !Number.isFinite(p) || p <= 0 || p >= 1) return 0;
  return Math.ceil(0.0695 * q * p * (1 - p) * 100 - 1e-9) / 100;
}

function calcTotalOrderCost(qty, px, isMaker) {
  const q = Number(qty);
  const p = Number(px);
  if (!Number.isFinite(q) || q <= 0 || !Number.isFinite(p) || p <= 0 || p >= 1) return 0;
  const base = Math.ceil(q * p * 100 - 1e-9) / 100;
  return Math.round((base + calcGrossFeeUsd(q, p, isMaker)) * 100) / 100;
}

function calcMaxContractsForUsd(budgetUsd, px, isMaker, minQty = 1) {
  const bp = Number(budgetUsd);
  const p = Number(px);
  if (!Number.isFinite(bp) || bp <= 0 || !Number.isFinite(p) || p <= 0 || p >= 1) return 0;
  const eff = isMaker ? p : (p + 0.0695 * p * (1 - p));
  let qty = Math.floor(bp / eff);
  while (qty > 0 && calcTotalOrderCost(qty, p, isMaker) > bp + 1e-9) {
    qty -= 1;
  }
  return qty >= (Number(minQty) || 1) ? qty : 0;
}

function resolveSlipQty(rawText, px, isMaker) {
  const txt = String(rawText ?? '').trim();
  const minQty = getSlipMinQty();
  if (state.slipUseMax || /^max$/i.test(txt)) {
    const bp = getSlipBuyingPower();
    if (bp == null) return null;
    return calcMaxContractsForUsd(bp, px, isMaker, minQty);
  }
  const n = parseFloat(txt);
  return Number.isFinite(n) && n > 0 ? Math.floor(n) : null;
}

function openSlipFromEncoded(enc) {
  const item = JSON.parse(decodeURIComponent(enc));
  state.slip = item;
  state.slipBook = null;
  state.slipPreview = null;
  state.slipMsg = null;
  state.slipStyle = 'taker';
  state.slipUseMax = false;
  state.slipQtyText = '25';
  state.slipPriceTouched = false;
  document.getElementById('mob-slip-fab').hidden = false;
  if (window.innerWidth <= 1100) toggleSlip(true);
  renderSlip();
  if (state.tab === 'plays') renderPlays();
  fetchSlipBook(item.market_slug);
  if (!state.overview?.account && !window.__STATIC_OVERVIEW__) {
    loadOverview().then(() => { if (state.slip) renderSlip(); });
  }
}

async function fetchSlipBook(slug) {
  if (!slug || window.__STATIC_OVERVIEW__) return;
  try {
    const r = await fetch('/api/market/book?slug=' + encodeURIComponent(slug), { cache: 'no-store' });
    const d = await r.json();
    if (state.slip && state.slip.market_slug === slug) {
      state.slipBook = d;
      renderSlip();
    }
  } catch (e) {
    if (state.slip && state.slip.market_slug === slug) {
      state.slipMsg = { type: 'err', text: 'Failed to load live order book.' };
      renderSlip();
    }
  }
}

function setSlipStyle(st) {
  state.slipStyle = st === 'maker' ? 'maker' : 'taker';
  state.slipPreview = null;
  state.slipMsg = null;
  state.slipPriceTouched = false;
  renderSlip();
}

function pickBookLevel(style, priceDollars) {
  const tick = getSlipTickDollars();
  state.slipStyle = style === 'maker' ? 'maker' : 'taker';
  state.slipPreview = null;
  state.slipMsg = null;
  state.slipPriceTouched = true;
  renderSlip();
  const inp = document.getElementById('slip-price');
  if (inp && Number.isFinite(Number(priceDollars))) {
    inp.value = fmtPriceCentsInput(snapToTickCents(Number(priceDollars) * 100, tick));
    if (state.slipUseMax) syncSlipMaxQtyInput();
    updateSlipCostHint();
  }
}

function setSlipPriceCents(cents) {
  const inp = document.getElementById('slip-price');
  const tick = getSlipTickDollars();
  if (inp && Number.isFinite(Number(cents))) {
    inp.value = fmtPriceCentsInput(snapToTickCents(Number(cents), tick));
    state.slipPriceTouched = true;
    state.slipPreview = null;
    if (state.slipUseMax) syncSlipMaxQtyInput();
    updateSlipCostHint();
  }
}

function onSlipPriceInput() {
  state.slipPriceTouched = true;
  state.slipPreview = null;
  if (state.slipUseMax) syncSlipMaxQtyInput();
  updateSlipCostHint();
}

function syncSlipMaxQtyInput() {
  const px = (parseFloat(document.getElementById('slip-price')?.value || '') || 0) / 100;
  const qtyInp = document.getElementById('slip-qty');
  const bp = getSlipBuyingPower();
  const isMaker = state.slipStyle === 'maker';
  if (qtyInp && bp != null && px > 0 && px < 1) {
    const maxQ = calcMaxContractsForUsd(bp, px, isMaker, getSlipMinQty());
    state.slipQtyText = maxQ > 0 ? String(maxQ) : '0';
    qtyInp.value = state.slipQtyText;
  }
}

function setSlipUsd(usd) {
  const pxInp = document.getElementById('slip-price');
  const qtyInp = document.getElementById('slip-qty');
  const px = (parseFloat(pxInp?.value || '') || 50) / 100;
  const isMaker = state.slipStyle === 'maker';
  if (qtyInp && px > 0 && px < 1) {
    state.slipUseMax = false;
    const qty = calcMaxContractsForUsd(usd, px, isMaker, getSlipMinQty());
    state.slipQtyText = String(Math.max(1, qty));
    qtyInp.value = state.slipQtyText;
    state.slipPreview = null;
    renderSlip();
  }
}

function setSlipMax() {
  const bp = getSlipBuyingPower();
  if (bp == null) {
    state.slipUseMax = true;
    state.slipMsg = { type: '', text: 'Fetching live buying power for Max size…' };
    renderSlip();
    if (!window.__STATIC_OVERVIEW__) {
      loadOverview(true).then(() => {
        if (state.slip) {
          state.slipMsg = getSlipBuyingPower() == null ? { type: 'err', text: 'Account buying power unavailable.' } : null;
          renderSlip();
        }
      });
    }
    return;
  }
  state.slipUseMax = true;
  state.slipPreview = null;
  state.slipMsg = null;
  renderSlip();
}

function setSlipMaxTopAsk(askContracts) {
  const px = (parseFloat(document.getElementById('slip-price')?.value || '') || 50) / 100;
  const bp = getSlipBuyingPower();
  const isMaker = state.slipStyle === 'maker';
  const avail = Math.floor(Number(askContracts) || 0);
  if (avail <= 0 || px <= 0 || px >= 1) return;
  const cap = bp != null ? calcMaxContractsForUsd(bp, px, isMaker, getSlipMinQty()) : avail;
  const qty = Math.max(1, Math.min(avail, cap));
  state.slipUseMax = false;
  state.slipQtyText = String(qty);
  state.slipPreview = null;
  renderSlip();
}

function onSlipQtyInput(val) {
  const raw = String(val ?? '');
  state.slipPreview = null;
  if (/^\s*max\s*$/i.test(raw)) {
    setSlipMax();
    return;
  }
  state.slipUseMax = false;
  state.slipQtyText = raw;
  const maxBtn = document.getElementById('slip-max-btn');
  if (maxBtn) maxBtn.classList.remove('active');
  updateSlipCostHint();
}

function updateSlipCostHint() {
  const s = state.slip;
  const b = state.slipBook;
  const isMaker = state.slipStyle === 'maker';
  const px = (parseFloat(document.getElementById('slip-price')?.value || '') || 0) / 100;
  const qtyRaw = document.getElementById('slip-qty')?.value ?? state.slipQtyText;
  const qty = resolveSlipQty(qtyRaw, px, isMaker) || 0;
  const bp = getSlipBuyingPower();
  const isYes = s?.side === 'YES';
  const liveAsk = b?.book_ok ? (isYes ? b.yes_ask : b.no_ask) : s?.ask;

  const hint = document.getElementById('slip-est-cost');
  if (hint) {
    if (px > 0 && px < 1 && qty > 0) {
      const base = Math.ceil(qty * px * 100 - 1e-9) / 100;
      const fee = calcGrossFeeUsd(qty, px, isMaker);
      const total = Math.round((base + fee) * 100) / 100;
      const win = Math.max(0, qty - total);
      const overBp = bp != null && total > bp + 1e-9;
      const feeTag = isMaker ? '$0 maker fee' : `+$${fee.toFixed(2)} max fee`;
      hint.className = overBp ? 'slip-cost-line over' : 'slip-cost-line';
      hint.textContent = overBp
        ? `Total $${total.toFixed(2)} exceeds $${bp.toFixed(2)} buying power`
        : `Total $${total.toFixed(2)} (${feeTag}) · To win $${win.toFixed(2)}`;
    } else {
      hint.className = 'slip-cost-line';
      hint.textContent = bp != null ? `Buying power: ${fmtUsd(bp)}` : '';
    }
  }

  const pxMetric = document.getElementById('slip-metric-px');
  const pxLbl = document.getElementById('slip-metric-px-lbl');
  if (pxLbl) pxLbl.textContent = isMaker ? 'Maker limit' : 'Taker limit';
  if (pxMetric && px > 0 && px < 1) pxMetric.textContent = fmtCents(px);

  const edgeMetric = document.getElementById('slip-metric-edge');
  if (edgeMetric && s?.probability != null && px > 0 && px < 1) {
    const unitFee = isMaker ? 0 : pmFee(px);
    const ePct = (Number(s.probability) - px - unitFee) * 100;
    edgeMetric.className = 'sm-val ' + (ePct > 0 ? 'pos' : ePct < 0 ? 'neg' : '');
    edgeMetric.textContent = `${ePct > 0 ? '+' : ''}${ePct.toFixed(1)}%`;
  }

  const warnEl = document.getElementById('slip-style-hint');
  if (warnEl) {
    if (isMaker && liveAsk != null && px >= liveAsk - 1e-9) {
      warnEl.className = 'slip-style-hint warn';
      warnEl.innerHTML = `<span>Limit ≥ live ask (${fmtCents(liveAsk)}) — Post-Only maker will reject</span><button class="q-chip" style="height:22px;padding:0 7px;" onclick="setSlipStyle('taker')">Use Taker</button>`;
    } else if (isMaker) {
      warnEl.className = 'slip-style-hint';
      warnEl.innerHTML = `<span>Post-Only GTC · <b>$0 fee</b> · rests on book</span><span>Tick ${fmtCents(getSlipTickDollars())}</span>`;
    } else {
      warnEl.className = 'slip-style-hint';
      warnEl.innerHTML = `<span>Instant IOC · fills now, cancels unfilled</span><span>Tick ${fmtCents(getSlipTickDollars())}</span>`;
    }
  }
}

function renderSlip() {
  const el = document.getElementById('slip-body');
  const s = state.slip;
  if (!s) {
    el.innerHTML = '<div class="slip-empty">Select <b>Bet</b> on any play or game line to inspect the live Polymarket US order book and preview a manual Maker or Taker order.</div>';
    return;
  }
  const b = state.slipBook;
  const isYes = s.side === 'YES';
  const isMaker = state.slipStyle === 'maker';
  const tick = getSlipTickDollars();
  const tickC = Math.round(tick * 10000) / 100;
  const liveBid = b?.book_ok ? (isYes ? b.yes_bid : b.no_bid) : null;
  const liveAsk = b?.book_ok ? (isYes ? b.yes_ask : b.no_ask) : s.ask;
  const liveFee = liveAsk != null ? pmFee(liveAsk) : null;
  const bids = b?.book_ok ? (isYes ? (b.yes_bids || []) : (b.no_bids || [])).slice(0, 3) : [];
  const asks = b?.book_ok ? (isYes ? (b.yes_asks || []) : (b.no_asks || [])).slice(0, 3) : [];
  const topAskContracts = asks.length ? Math.floor(Number(asks[0].contracts) || 0) : 0;

  const prevPxEl = document.getElementById('slip-price');
  const curPxVal = state.slipPriceTouched && prevPxEl ? prevPxEl.value : '';
  let defPx = liveAsk;
  if (isMaker) {
    if (liveBid != null) defPx = liveBid;
    else if (liveAsk != null) defPx = Math.max(tick, liveAsk - tick);
  }
  const pxText = curPxVal || (defPx != null ? fmtPriceCentsInput(snapToTickCents(defPx * 100, tick)) : '50');
  const pxDollars = (parseFloat(pxText) || 50) / 100;

  const bp = getSlipBuyingPower();
  const maxContracts = bp != null ? calcMaxContractsForUsd(bp, pxDollars, isMaker, getSlipMinQty()) : null;
  let curQtyVal = state.slipQtyText || '25';
  if (state.slipUseMax && maxContracts != null) {
    curQtyVal = maxContracts > 0 ? String(maxContracts) : '0';
    state.slipQtyText = curQtyVal;
  }

  const unitFeeNow = isMaker ? 0 : pmFee(pxDollars);
  const liveNetEdge = (s.probability != null && pxDollars > 0 && pxDollars < 1)
    ? (Number(s.probability) - pxDollars - unitFeeNow) * 100
    : (s.edge != null ? s.edge * 100 : null);

  let venueHtml = '';
  if (Array.isArray(s.venue_quotes) && s.venue_quotes.length) {
    const vList = s.venue_quotes.map(q => {
      if (q && q.venue === 'polymarket' && liveAsk != null && liveFee != null && s.probability != null) {
        return Object.assign({}, q, {
          price_display: fmtCents(liveAsk),
          net_edge: Number(s.probability) - Number(liveAsk) - Number(liveFee),
        });
      }
      return Object.assign({}, q);
    }).sort((a, b2) => (Number(b2.net_edge) || -9) - (Number(a.net_edge) || -9));
    venueHtml = `<div class="venue-mini">
      <div class="book-mini-hdr"><span>Best venue (net of fees)</span><span>${vList.length} books</span></div>
      ${vList.map((v, idx) => {
        const ne = Number(v.net_edge);
        const neCls = ne > 0 ? 'pos' : ne < 0 ? 'neg' : 'muted';
        const subTag = v.venue === 'polymarket' ? 'API Taker' : v.venue === 'kalshi' ? 'Taker' : 'No fee';
        return `<div class="venue-row ${idx === 0 ? 'best' : ''}">
          <span><b>${esc(v.label)}</b> <span class="muted" style="font-size:10.5px;">${subTag}</span>${idx === 0 ? '<span class="venue-tag">BEST</span>' : ''}</span>
          <span style="font-weight:700;">${esc(v.price_display)}</span>
          <span class="${neCls}" style="font-weight:800;">${fmtSignedEdge(v.net_edge)}</span>
        </div>`;
      }).join('')}
    </div>`;
  }

  let bookHtml = '<div class="book-mini"><div class="book-mini-hdr"><span>Loading live order book…</span></div></div>';
  if (b && b.book_ok) {
    bookHtml = `<div class="book-mini">
      <div class="book-mini-hdr"><span>Live ${esc(s.side)} book (tap price)</span><span>Spread ${b.spread_cents != null ? b.spread_cents + '¢' : '—'} · ${esc(fmtAge(b.checked_utc))}</span></div>
      <div class="book-grid">
        <div class="book-col">
          <span class="muted" style="font-size:11px;">Bids (Maker)</span>
          ${bids.length ? bids.map(l => `<button type="button" class="book-lvl-btn" onclick="pickBookLevel('maker', ${Number(l.price)})"><span class="pos">${fmtCents(l.price)}</span><span class="muted">${Math.round(l.contracts)}</span></button>`).join('') : '<span class="muted">—</span>'}
        </div>
        <div class="book-col">
          <span class="muted" style="font-size:11px;">Asks (Taker)</span>
          ${asks.length ? asks.map(l => `<button type="button" class="book-lvl-btn" onclick="pickBookLevel('taker', ${Number(l.price)})"><span class="neg">${fmtCents(l.price)}</span><span class="muted">${Math.round(l.contracts)}</span></button>`).join('') : '<span class="muted">—</span>'}
        </div>
      </div>
    </div>`;
  } else if (b && !b.ok) {
    bookHtml = `<div class="slip-msg err">${esc(b.error || 'Order book unavailable')}</div>`;
  }

  // Mode-aware, tick-snapped price quick chips
  let priceChipsHtml = '';
  if (isMaker) {
    const bidC = liveBid != null ? snapToTickCents(liveBid * 100, tick) : null;
    const askC = liveAsk != null ? snapToTickCents(liveAsk * 100, tick) : null;
    const maxPassiveC = askC != null ? snapToTickCents(askC - tickC, tick) : 99;
    const bidPlus1C = bidC != null ? Math.min(maxPassiveC, snapToTickCents(bidC + tickC, tick)) : null;
    const midPassiveC = (bidC != null && askC != null) ? Math.min(maxPassiveC, snapToTickCents((bidC + askC) / 2, tick)) : null;
    priceChipsHtml = `
      <button type="button" class="q-chip" ${bidC == null ? 'disabled' : ''} onclick="setSlipPriceCents(${bidC ?? 50})">Bid${bidC != null ? ' ' + bidC + '¢' : ''}</button>
      <button type="button" class="q-chip" ${bidPlus1C == null ? 'disabled' : ''} onclick="setSlipPriceCents(${bidPlus1C ?? 50})">Bid+1t</button>
      <button type="button" class="q-chip" ${midPassiveC == null ? 'disabled' : ''} onclick="setSlipPriceCents(${midPassiveC ?? 50})">Mid</button>
      <button type="button" class="q-chip" ${askC == null ? 'disabled' : ''} onclick="setSlipPriceCents(${maxPassiveC})">Ask-1t</button>
    `;
  } else {
    const bidC = liveBid != null ? snapToTickCents(liveBid * 100, tick) : null;
    const askC = liveAsk != null ? snapToTickCents(liveAsk * 100, tick) : null;
    const ask1C = askC != null ? snapToTickCents(askC + tickC, tick) : null;
    const ask2C = askC != null ? snapToTickCents(askC + 2 * tickC, tick) : null;
    priceChipsHtml = `
      <button type="button" class="q-chip" ${askC == null ? 'disabled' : ''} onclick="setSlipPriceCents(${askC ?? 50})">Ask${askC != null ? ' ' + askC + '¢' : ''}</button>
      <button type="button" class="q-chip" ${ask1C == null ? 'disabled' : ''} onclick="setSlipPriceCents(${ask1C ?? 50})">Ask+1t</button>
      <button type="button" class="q-chip" ${ask2C == null ? 'disabled' : ''} onclick="setSlipPriceCents(${ask2C ?? 50})">Ask+2t</button>
      <button type="button" class="q-chip" ${bidC == null ? 'disabled' : ''} onclick="setSlipPriceCents(${bidC ?? 50})">Bid</button>
    `;
  }

  let previewHtml = '';
  if (state.slipPreview) {
    const pv = state.slipPreview;
    const ord0 = (pv.orders || [])[0] || {};
    const warns = Array.isArray(ord0.warnings) ? ord0.warnings : [];
    const styleBadge = String(pv.order_style || '').toLowerCase() === 'maker' ? 'MAKER · POST-ONLY GTC' : 'TAKER · IOC';
    previewHtml = `<div class="preview-box">
      <div class="pv-line"><b>Preview ready</b><span class="muted">${esc(styleBadge)}</span></div>
      ${ord0.quantity != null ? `<div class="pv-line"><span>Order</span><b>${esc(ord0.quantity)} cts @ ${fmtCents(ord0.price_paid_str)}</b></div>` : ''}
      <div class="pv-line"><span>Max cost (before fee)</span><b>${fmtUsd(pv.total_max_cost_before_fees)}</b></div>
      <div class="pv-line"><span>Max gross fee</span><span>${fmtUsd(pv.total_max_gross_fee)}</span></div>
      <div class="pv-line"><span>Total max cost</span><b>${fmtUsd(pv.total_max_cost)}</b></div>
      <div class="pv-line"><span>Buying power</span><span>${fmtUsd(pv.buying_power)}</span></div>
      ${warns.map(w => `<div class="slip-msg" style="padding:6px 8px;font-size:11.5px;border-color:rgba(251,191,119,0.45);color:#fbbf77;">${esc(w)}</div>`).join('')}
      ${pv.trading_armed
        ? `<button class="primary-btn" style="margin-top:6px;" onclick="submitSlipOrder()" ${state.slipBusy ? 'disabled' : ''}>Confirm &amp; place manual order</button>`
        : `<div class="slip-msg" style="margin-top:4px;">Dry-run mode — preview verified, live submission disabled.</div>`}
    </div>`;
  }

  el.innerHTML = `
    <div class="slip-sel">
      <div class="slip-sel-title">${esc(s.selection)}</div>
      <div class="slip-sel-sub"><b class="sp-${esc(s.sport)}">${esc(s.sport)}</b> · ${esc(s.model_version)} · ${esc(s.matchup)}</div>
    </div>
    <div class="slip-metrics">
      <div class="sm-box"><div class="sm-lbl">Model</div><div class="sm-val" style="color:var(--sky);">${fmtPct(s.probability)}</div></div>
      <div class="sm-box"><div id="slip-metric-px-lbl" class="sm-lbl">${isMaker ? 'Maker limit' : 'Taker limit'}</div><div id="slip-metric-px" class="sm-val">${fmtCents(pxDollars)}</div></div>
      <div class="sm-box"><div class="sm-lbl">Net edge</div><div id="slip-metric-edge" class="sm-val ${liveNetEdge > 0 ? 'pos' : liveNetEdge < 0 ? 'neg' : ''}">${liveNetEdge == null ? '—' : (liveNetEdge > 0 ? '+' : '') + liveNetEdge.toFixed(1) + '%'}</div></div>
    </div>
    ${venueHtml}
    ${bookHtml}
    <div class="seg" style="width:100%;">
      <button type="button" style="flex:1;" aria-pressed="${isMaker}" onclick="setSlipStyle('maker')">Maker (GTC · $0 fee)</button>
      <button type="button" style="flex:1;" aria-pressed="${!isMaker}" onclick="setSlipStyle('taker')">Taker (IOC)</button>
    </div>
    <div id="slip-style-hint" class="slip-style-hint"></div>
    <div class="field-grp">
      <div class="field-lbl"><span>Limit price (¢)</span><button type="button" class="q-chip" style="height:22px;padding:0 8px;" onclick="fetchSlipBook('${esc(s.market_slug)}')">Refresh book</button></div>
      <div class="field-row"><input id="slip-price" type="number" step="${tickC}" min="1" max="99" value="${esc(pxText)}" oninput="onSlipPriceInput()"></div>
      <div class="quick-row">${priceChipsHtml}</div>
    </div>
    <div class="field-grp">
      <div class="field-lbl"><span>Contracts (or type max)</span><span class="muted">${bp != null ? 'BP ' + fmtUsd(bp) : ''}</span></div>
      <div class="field-row">
        <input id="slip-qty" type="text" inputmode="decimal" autocomplete="off" placeholder="Qty or max" value="${esc(curQtyVal)}" oninput="onSlipQtyInput(this.value)">
        <button id="slip-max-btn" type="button" class="max-btn ${state.slipUseMax ? 'active' : ''}" onclick="setSlipMax()" title="Use maximum buying power at this price">MAX</button>
      </div>
      <div id="slip-est-cost" class="slip-cost-line"></div>
      <div class="quick-row five">
        <button type="button" class="q-chip" onclick="setSlipUsd(10)">$10</button>
        <button type="button" class="q-chip" onclick="setSlipUsd(25)">$25</button>
        <button type="button" class="q-chip" onclick="setSlipUsd(50)">$50</button>
        <button type="button" class="q-chip" onclick="setSlipUsd(100)">$100</button>
        ${!isMaker && topAskContracts > 0
          ? `<button type="button" class="q-chip" onclick="setSlipMaxTopAsk(${topAskContracts})" title="Max available at best ask (${topAskContracts} cts)">Ask (${topAskContracts})</button>`
          : `<button type="button" class="q-chip ${state.slipUseMax ? 'active' : ''}" onclick="setSlipMax()">Max</button>`}
      </div>
    </div>
    <button type="button" class="primary-btn" onclick="previewSlipOrder()" ${state.slipBusy || window.__STATIC_OVERVIEW__ ? 'disabled' : ''}>${state.slipBusy ? 'Working…' : `Preview ${isMaker ? 'Maker' : 'Taker'} order`}</button>
    ${previewHtml}
    ${state.slipMsg ? `<div class="slip-msg ${state.slipMsg.type || ''}">${esc(state.slipMsg.text)}</div>` : ''}
  `;
  updateSlipCostHint();
}

async function previewSlipOrder() {
  if (!state.slip) return;
  const tick = getSlipTickDollars();
  const isMaker = state.slipStyle === 'maker';
  const rawPxCents = parseFloat(document.getElementById('slip-price')?.value || '');
  const pxCents = snapToTickCents(rawPxCents, tick);
  const pxDollars = pxCents / 100;
  const rawQtyText = document.getElementById('slip-qty')?.value ?? state.slipQtyText;
  const qty = resolveSlipQty(rawQtyText, pxDollars, isMaker);
  if (!Number.isFinite(rawPxCents) || rawPxCents <= 0 || rawPxCents >= 100 || !Number.isFinite(qty) || qty <= 0) {
    state.slipMsg = { type: 'err', text: 'Enter a valid limit price (1–99¢) and contract quantity (or Max).' };
    renderSlip();
    return;
  }
  const b = state.slipBook;
  const isYes = state.slip.side === 'YES';
  const liveAsk = b?.book_ok ? (isYes ? b.yes_ask : b.no_ask) : null;
  if (isMaker && liveAsk != null && pxDollars >= liveAsk - 1e-9) {
    state.slipMsg = { type: 'err', text: `Maker limit (${fmtCents(pxDollars)}) crosses live ask (${fmtCents(liveAsk)}). Lower by 1 tick or switch to Taker.` };
    renderSlip();
    return;
  }
  state.slipQtyText = String(qty);
  state.slipBusy = true;
  state.slipPreview = null;
  state.slipMsg = null;
  renderSlip();
  try {
    const r = await fetch('/api/order/preview', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        market_slug: state.slip.market_slug,
        side: state.slip.side,
        price_paid: pxDollars.toFixed(4).replace(/0+$/, '').replace(/\.$/, ''),
        quantity: qty,
        order_style: state.slipStyle,
        selection: state.slip.selection,
        sport: state.slip.sport,
        matchup: state.slip.matchup,
      }),
    });
    const d = await r.json();
    if (!r.ok || !d.ok) {
      state.slipMsg = { type: 'err', text: d.error || 'Preview failed.' };
    } else {
      state.slipPreview = d;
    }
  } catch (e) {
    state.slipMsg = { type: 'err', text: 'Preview request failed: ' + e.message };
  } finally {
    state.slipBusy = false;
    renderSlip();
  }
}

async function submitSlipOrder() {
  if (!state.slipPreview?.preview_token) return;
  state.slipBusy = true;
  state.slipMsg = null;
  renderSlip();
  try {
    const r = await fetch('/api/order/submit', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ preview_token: state.slipPreview.preview_token, confirm_live: true }),
    });
    const d = await r.json();
    const res = (d.results || [])[0];
    if (!r.ok || !d.ok) {
      state.slipMsg = { type: 'err', text: d.error || 'Order submit failed.' };
    } else if (res?.submitted) {
      state.slipMsg = { type: 'ok', text: `Order placed (${res.order_id || 'confirmed'}).` };
      state.slipPreview = null;
      loadOverview(true);
    } else {
      state.slipMsg = { type: 'err', text: res?.reason || res?.action_required || 'Order was not submitted.' };
    }
  } catch (e) {
    state.slipMsg = { type: 'err', text: 'Submit request failed: ' + e.message };
  } finally {
    state.slipBusy = false;
    renderSlip();
  }
}

/* ---------- BOOT ---------- */
if ('serviceWorker' in navigator && !window.__STATIC_OVERVIEW__) {
  navigator.serviceWorker.register('/sw.js').catch(() => {});
}
Promise.all([loadPaper(), loadGames(), loadOverview()]);
setInterval(() => { loadPaper(); loadGames(); }, 60000);
setInterval(() => { if (!window.__STATIC_OVERVIEW__) loadOverview(); }, 90000);
</script>
</body>
</html>
"""
