"""Read-only "Agent Models" view: Antigravity vs Claude Code vs Codex.

Builds one JSON-safe payload that lets the Edge dashboard show all three
coding agents' models side by side in the same shape as the Antigravity
(live-in-Edge) models.

Sources (all read-only, all optional - a missing source degrades to an
explanatory note, never an exception):
  * Antigravity  -> the live Edge overview (configs/models + clean paper record
                    + current pure-model plays), passed in by the caller.
  * Claude Code  -> data/reports/claude_v1_board.json (written by the
                    claude_v1 daemon job: forward board, market test, maker
                    paper-bid tracker).
  * Codex        -> Quant Lab shared state (shared_brief.md / models.jsonl /
                    findings.jsonl): dev walk-forward leaderboard and findings.
                    Codex has no pick/forecast output yet, and the payload says so.

Nothing here places, previews, or cancels an order, and nothing writes.
Lab provider -> agent mapping: gemini=Antigravity, claude=Claude Code,
openai=Codex.
"""
from __future__ import annotations

import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DEFAULT_SHARED_DIR = Path(os.environ.get("QUANT_LAB_SHARED_DIR", "/opt/quant-lab-v2/state/shared"))
CLAUDE_BOARD_NAME = "claude_v1_board.json"

PROVIDER_TO_AGENT = {"gemini": "antigravity", "claude": "claude", "openai": "codex", "incumbent": "incumbent"}

AGENT_META: dict[str, dict[str, str]] = {
    "antigravity": {
        "name": "Antigravity",
        "engine": "Gemini",
        "status": "LIVE_IN_EDGE",
        "status_label": "Live in Edge",
        "blurb": "Built the core platform and the nfl/nba/nhl/ncaab models Edge serves today.",
    },
    "claude": {
        "name": "Claude Code",
        "engine": "Claude",
        "status": "PAPER_FORWARD_TEST",
        "status_label": "Paper forward-test",
        "blurb": "Standalone claude_v1-v3 game models with a live board and maker paper-bid tracker. Picks that clear Edge's model-EV filters appear in Model Plays with a Claude Code badge.",
    },
    "codex": {
        "name": "Codex",
        "engine": "OpenAI",
        "status": "RESEARCH_ONLY",
        "status_label": "Research only",
        "blurb": "Round-1 challenger configs (XGBoost L2 tuning) scored offline. No picks or forecasts yet.",
    },
}

_LB_HEADER = re.compile(r"^###\s+(\S+)\s*$")
_LB_ROW = re.compile(
    r"^-\s+`(?P<id>[^`]+)`\s+\((?P<prov>[a-z]+)\s*/\s*(?P<model>[^)]+)\):\s*"
    r"LL=(?P<ll>[-\d.]+)\s*\|\s*Brier=(?P<brier>[-\d.]+)\s*\|\s*ECE=(?P<ece>[-\d.]+)\s*\|\s*N=(?P<n>\d+)"
)

_CACHE: dict[str, tuple[float, Any]] = {}


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _num(x: Any, nd: int | None = None) -> float | None:
    try:
        if x is None or isinstance(x, bool):
            return None
        v = float(x)
        if v != v or v in (float("inf"), float("-inf")):
            return None
        return round(v, nd) if nd is not None else v
    except (TypeError, ValueError):
        return None


def _load_json(path: Path) -> Any | None:
    """Parse a JSON file; cache by mtime so a 60s dashboard poll is cheap."""
    try:
        mtime = path.stat().st_mtime
    except OSError:
        return None
    key = str(path)
    hit = _CACHE.get(key)
    if hit and hit[0] == mtime:
        return hit[1]
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    _CACHE[key] = (mtime, data)
    return data


def _load_jsonl(path: Path, limit: int = 500) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    try:
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                if isinstance(row, dict):
                    out.append(row)
    except OSError:
        return []
    return out[-limit:]


def parse_leaderboard(text: str) -> dict[str, list[dict[str, Any]]]:
    """Parse the `Current Leaderboard` block of shared_brief.md.

    Returns {SPORT: [row, ...]}; each row carries agent, model_id, ll, brier,
    ece, n and delta_ll / delta_brier versus that sport's incumbent baseline.
    """
    board: dict[str, list[dict[str, Any]]] = {}
    sport: str | None = None
    for raw in text.splitlines():
        line = raw.rstrip()
        if line.startswith("## ") and "Leaderboard" not in line:
            sport = None  # left the leaderboard section
            continue
        m = _LB_HEADER.match(line)
        if m:
            sport = m.group(1).upper()
            board.setdefault(sport, [])
            continue
        if sport is None:
            continue
        r = _LB_ROW.match(line)
        if not r:
            continue
        prov = r.group("prov")
        board[sport].append(
            {
                "sport": sport,
                "id": r.group("id"),
                "provider": prov,
                "agent": PROVIDER_TO_AGENT.get(prov, prov),
                "model_id": r.group("model").strip(),
                "ll": _num(r.group("ll")),
                "brier": _num(r.group("brier")),
                "ece": _num(r.group("ece")),
                "n": int(r.group("n")),
            }
        )
    for sport, rows in board.items():
        base = next((x for x in rows if x["provider"] == "incumbent"), None)
        for x in rows:
            if base and x["ll"] is not None and base["ll"] is not None:
                x["delta_ll"] = round(x["ll"] - base["ll"], 5)
                x["delta_brier"] = round((x["brier"] or 0) - (base["brier"] or 0), 5) if x["brier"] is not None and base["brier"] is not None else None
            else:
                x["delta_ll"] = None
                x["delta_brier"] = None
        rows.sort(key=lambda x: (x["ll"] is None, x["ll"] if x["ll"] is not None else 0))
    return board


def _source(name: str, path: Path | None, ok: bool, note: str = "") -> dict[str, Any]:
    age = None
    if path is not None:
        try:
            age = int(max(0, datetime.now(timezone.utc).timestamp() - path.stat().st_mtime))
        except OSError:
            age = None
    return {"name": name, "ok": bool(ok), "path": str(path) if path else None, "age_sec": age, "note": note}


# --------------------------------------------------------------------------- Antigravity
def build_antigravity(
    by_model_clean: dict[str, Any] | None,
    model_configs: list[dict[str, Any]] | None,
    model_plays: list[dict[str, Any]] | None,
    clean_summary: dict[str, Any] | None,
    leaderboard: dict[str, list[dict[str, Any]]],
    max_plays: int = 30,
) -> dict[str, Any]:
    by_model_clean = by_model_clean or {}
    models: list[dict[str, Any]] = []
    for cfg in model_configs or []:
        ver = str(cfg.get("model_version") or "")
        summ = by_model_clean.get(ver) or {}
        models.append(
            {
                "version": ver,
                "sport": str(cfg.get("sport") or "").upper(),
                "min_ev_pct": _num(cfg.get("min_ev_pct")),
                "market_blend_weight": _num(cfg.get("market_blend_weight")),
                "n_features": cfg.get("n_features"),
                "settled": int(summ.get("settled") or 0),
                "pending": int(summ.get("pending") or 0),
                "win_rate_pct": _num(summ.get("win_rate_pct")),
                "exp_win_rate_pct": _num(summ.get("exp_win_rate_pct")),
                "units_net": _num(summ.get("units_net"), 2),
                "mean_clv_cents": _num(summ.get("mean_clv_cents"), 2),
                "brier": _num(summ.get("brier"), 4),
                "log_loss": _num(summ.get("log_loss"), 4),
            }
        )
    models.sort(key=lambda m: (m["sport"], m["version"]))

    plays: list[dict[str, Any]] = []
    for p in model_plays or []:
        plays.append(
            {
                "sport": p.get("sport"),
                "model": p.get("model_version"),
                "matchup": p.get("matchup"),
                "market_type": p.get("market_type"),
                "selection": p.get("selection"),
                "slug": p.get("market_slug"),
                "start_utc": p.get("start_time"),
                "model_prob": _num(p.get("model_prob"), 4),
                "price": _num(p.get("price_paid"), 4),
                "edge_pct": _num(p.get("fee_adj_ev_pct"), 2),
                "maker_edge_pct": _num(p.get("maker_ev_pct"), 2),
                "tag": p.get("signal") or p.get("exec_tag"),
            }
        )
    plays.sort(key=lambda x: (x["edge_pct"] is None, -(x["edge_pct"] or 0)))

    record = None
    if clean_summary:
        record = {
            "scope": "clean tiers, paper",
            "settled": int(clean_summary.get("settled") or 0),
            "pending": int(clean_summary.get("pending") or 0),
            "wins": int(clean_summary.get("wins") or 0),
            "losses": int(clean_summary.get("losses") or 0),
            "win_rate_pct": _num(clean_summary.get("win_rate_pct")),
            "exp_win_rate_pct": _num(clean_summary.get("exp_win_rate_pct")),
            "units_net": _num(clean_summary.get("units_net"), 2),
            "mean_clv_cents": _num(clean_summary.get("mean_clv_cents"), 2),
            "beat_close_pct": _num(clean_summary.get("beat_close_pct")),
            "brier": _num(clean_summary.get("brier"), 4),
        }

    lab = [x for rows in leaderboard.values() for x in rows if x["agent"] == "antigravity"]
    return {
        "id": "antigravity",
        **AGENT_META["antigravity"],
        "models": models,
        "plays": plays[:max_plays],
        "plays_total": len(plays),
        "record": record,
        "lab_rows": lab,
        "notes": [
            "Models are the versioned configs Edge serves (configs/models). Record is the clean-tier paper ledger across all Antigravity versions.",
        ],
    }


# --------------------------------------------------------------------------- Claude
def build_claude(
    reports_dir: Path,
    leaderboard: dict[str, list[dict[str, Any]]],
    max_plays: int = 30,
) -> tuple[dict[str, Any], dict[str, Any]]:
    path = Path(reports_dir) / CLAUDE_BOARD_NAME
    board = _load_json(path)
    meta = {"id": "claude", **AGENT_META["claude"]}
    lab = [x for rows in leaderboard.values() for x in rows if x["agent"] == "claude"]

    if not isinstance(board, dict):
        out = {
            **meta,
            "models": [],
            "plays": [],
            "plays_total": 0,
            "record": None,
            "maker": None,
            "lab_rows": lab,
            "updated_utc": None,
            "notes": [f"Claude board not found at {path}. The claude_v1 daemon job may not have run yet."],
        }
        return out, _source("claude_board", path, False, "missing or unreadable")

    versions = board.get("model") or {}
    tests = board.get("market_test") or {}
    models: list[dict[str, Any]] = []
    for sport in sorted(set(versions) | set(tests)):
        t = tests.get(sport) or {}
        pm = t.get("polymarket") or {}
        ob = t.get("open_bets") or {}
        ll = _num(t.get("model"), 5)
        close = _num(t.get("close"), 5)
        models.append(
            {
                "sport": sport,
                "version": versions.get(sport) or t.get("version"),
                "n": t.get("n"),
                "ll": ll,
                "close_ll": close,
                "gap_vs_close": round(ll - close, 5) if ll is not None and close is not None else None,
                "weight_vs_close": _num(t.get("weight"), 3),
                "open_roi_pct": _num(ob.get("roi_pct"), 2),
                "pm_n": pm.get("n"),
                "pm_roi_pct": _num(pm.get("roi_pct"), 2),
                "pm_ci95_pct": pm.get("ci95_pct"),
            }
        )

    plays: list[dict[str, Any]] = []
    games_total = 0
    for sport, blk in (board.get("sports") or {}).items():
        for g in (blk or {}).get("games") or []:
            games_total += 1
            for m in g.get("markets") or []:
                verdict = str(m.get("verdict") or "")
                if verdict not in {"VALUE", "LEAN"}:
                    continue
                fair_edge = _num(m.get("fair_edge"))
                edge = _num(m.get("edge"))
                plays.append(
                    {
                        "sport": sport,
                        "model": g.get("version"),
                        "matchup": f"{g.get('away')} @ {g.get('home')}",
                        "market_type": m.get("type"),
                        "selection": f"{m.get('pick')} ({m.get('side')})" + (f" {m.get('line')}" if m.get("line") is not None else ""),
                        "slug": m.get("slug"),
                        "start_utc": g.get("start_utc"),
                        "model_prob": _num(m.get("model"), 4),
                        "price": _num(m.get("ask"), 4),
                        "edge_pct": round(fair_edge * 100, 2) if fair_edge is not None else None,
                        "maker_edge_pct": round(_num(m.get("maker_edge")) * 100, 2) if _num(m.get("maker_edge")) is not None else None,
                        "tag": verdict,
                        "taker_edge_pct": round(edge * 100, 2) if edge is not None else None,
                    }
                )
    plays.sort(key=lambda x: (x["edge_pct"] is None, -(x["edge_pct"] or 0)))

    rec = board.get("record") or {}
    finished = sum(int((v or {}).get("finished_games") or 0) for v in rec.values())
    record = {
        "scope": "forward forecasts graded",
        "settled": finished,
        "pending": games_total,
        "note": "No finished forward games yet." if finished == 0 else "",
    }

    maker_raw = board.get("maker") or {}
    groups: dict[str, Any] = {}
    for name, grp in (maker_raw.get("groups") or {}).items():
        fills = (grp or {}).get("fills") or {}
        groups[name] = {
            "waiting": (grp or {}).get("waiting"),
            "checked": (grp or {}).get("checked"),
            "filled": (grp or {}).get("filled"),
            "missed": (grp or {}).get("missed"),
            "fill_roi_pct": _num(fills.get("roi_pct"), 2),
        }
    maker = {"size_usd": _num(maker_raw.get("size")), "since": maker_raw.get("since"), "groups": groups}

    notes = [
        "Verdicts are Claude's own labels versus Pinnacle fair price (VALUE/LEAN). edge_pct is probability-points above the Pinnacle fair line; taker_edge_pct is after Polymarket fee.",
        "Claude's own market test shows claude_v1-v3 trailing the closing line in every sport, with NBA/NCAAB Polymarket taker backtest negative. Treat these as forward-test data, not a recommendation.",
    ]
    for sport, err in (board.get("errors") or {}).items():
        notes.append(f"{sport} board error: {err}")

    out = {
        **meta,
        "models": models,
        "plays": plays[:max_plays],
        "plays_total": len(plays),
        "record": record,
        "maker": maker,
        "lab_rows": lab,
        "updated_utc": board.get("generated_utc"),
        "notes": notes,
    }
    return out, _source("claude_board", path, True)


# --------------------------------------------------------------------------- Codex
def build_codex(
    shared_dir: Path,
    leaderboard: dict[str, list[dict[str, Any]]],
    max_findings: int = 8,
) -> dict[str, Any]:
    meta = {"id": "codex", **AGENT_META["codex"]}
    rows = [x for r in leaderboard.values() for x in r if x["agent"] == "codex"]
    models = [
        {
            "sport": r["sport"],
            "version": r["model_id"],
            "n": r["n"],
            "ll": r["ll"],
            "brier": r["brier"],
            "ece": r["ece"],
            "delta_ll": r["delta_ll"],
            "delta_brier": r["delta_brier"],
        }
        for r in rows
    ]
    models.sort(key=lambda m: m["sport"])

    findings = [
        f for f in _load_jsonl(Path(shared_dir) / "findings.jsonl") if str(f.get("provider") or "") == "openai"
    ]
    findings.sort(key=lambda f: str(f.get("timestamp_utc") or ""), reverse=True)
    recent = [
        {
            "sport": f.get("sport"),
            "verdict": f.get("verdict"),
            "do_not_repeat": bool(f.get("do_not_repeat")),
            "timestamp_utc": f.get("timestamp_utc"),
            "summary": str(f.get("summary") or "")[:300],
        }
        for f in findings[:max_findings]
    ]
    return {
        **meta,
        "models": models,
        "plays": [],
        "plays_total": 0,
        "record": None,
        "findings": recent,
        "lab_rows": rows,
        "updated_utc": None,
        "notes": [
            "Codex does not emit picks or forecasts. Its Round-1 challengers are single-parameter tweaks (XGBoost L2) of the Antigravity configs, scored offline on the shared dev walk-forward split.",
            "delta_ll and delta_brier are versus the frozen incumbent; negative is better. No holdout has been run.",
        ],
    }



# --------------------------------------------------------------------------- agent plays -> Edge
CLAUDE_MAX_BOARD_AGE_SEC = 6 * 3600


def claude_board_records(
    reports_dir: Path | str,
    *,
    max_age_sec: float = CLAUDE_MAX_BOARD_AGE_SEC,
    now: datetime | None = None,
    verdicts: frozenset[str] = frozenset({"VALUE", "LEAN"}),
) -> list[dict[str, Any]]:
    """Turn Claude's forward board into paper-ledger-shaped records.

    The records go through Edge's own `rank_pure_model_plays` (model probability vs
    Polymarket ask + taker fee), so Claude's picks are filtered exactly like
    Antigravity's. Only markets Claude itself tags VALUE or LEAN are emitted, and for
    the sports Claude anchors to Pinnacle (market_test.anchor, currently NBA/NCAAB, where
    the model earned zero weight beside the closing line) the probability used is the
    Pinnacle fair price, exactly as claude_v3 does. A stale board (older than `max_age_sec`) yields nothing so old
    prices never reach the order ticket. Pure data transform: no I/O except the read.
    """
    board = _load_json(Path(reports_dir) / CLAUDE_BOARD_NAME)
    if not isinstance(board, dict):
        return []
    gen = str(board.get("generated_utc") or "")
    try:
        gen_dt = datetime.strptime(gen, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
    except ValueError:
        return []
    ref = now or datetime.now(timezone.utc)
    if (ref - gen_dt).total_seconds() > max_age_sec:
        return []

    anchored = {str(s).upper() for s, t in (board.get("market_test") or {}).items() if (t or {}).get("anchor")}
    out: list[dict[str, Any]] = []
    for sport, blk in (board.get("sports") or {}).items():
        sport_u = str(sport).upper()
        for g in (blk or {}).get("games") or []:
            start = str(g.get("start_utc") or "")
            away, home = str(g.get("away") or ""), str(g.get("home") or "")
            ver = str(g.get("version") or (board.get("model") or {}).get(sport) or "claude_v1")
            for m in g.get("markets") or []:
                slug = str(m.get("slug") or "")
                side = str(m.get("side") or "").upper()
                mtype = str(m.get("type") or "").upper()
                ask, bid, model = _num(m.get("ask")), _num(m.get("bid")), _num(m.get("model"))
                if not slug or side not in {"YES", "NO"} or mtype not in {"ML", "SPREAD", "TOTAL"}:
                    continue
                if str(m.get("verdict") or "") not in verdicts:
                    continue
                fair = _num(m.get("fair"))
                use_fair = sport_u in anchored and fair is not None
                prob = fair if use_fair else model
                if ask is None or bid is None or model is None or not (0.02 <= ask <= 0.98) or bid > ask:
                    continue
                maker = _num(m.get("maker_bid"))
                pick = str(m.get("pick") or "")
                selection = f"{pick} ML ({side})" if mtype == "ML" else f"{pick} ({side})"
                out.append(
                    {
                        "source": "claude_board",
                        "agent": "claude",
                        "agent_name": "Claude Code",
                        "trade_id": f"{ver}__{slug}__{side}",
                        "sport": sport_u,
                        "model_version": ver,
                        "event_slug": f"{sport_u}-{away}-{home}-{start[:10]}".lower(),
                        "event_date": start[:10],
                        "start_time": start,
                        "market_slug": slug,
                        "market_type": mtype,
                        "line": m.get("line"),
                        "matchup": f"{away} @ {home}",
                        "away_team": away,
                        "home_team": home,
                        "side": side,
                        "selection": selection,
                        "price_paid": ask,
                        "side_bid": bid,
                        "maker_bid_price": maker if maker is not None else bid,
                        "market_mid_prob": round((ask + bid) / 2.0, 4),
                        "spread_cents": round((ask - bid) * 100.0, 2),
                        "tick": 0.01,
                        "raw_model_prob": prob,
                        "blended_prob": prob,
                        "prob_source": "pinnacle_anchor" if use_fair else "model",
                        "model_prob_original": model,
                        "snapshot_utc": gen,
                        "claude_verdict": m.get("verdict"),
                        "claude_fair_edge": _num(m.get("fair_edge")),
                    }
                )
    return out


def merge_agent_plays(
    base: list[dict[str, Any]],
    extra: list[dict[str, Any]],
    *,
    top_n: int = 80,
) -> tuple[list[dict[str, Any]], int]:
    """Merge agent plays into the Model Plays list without slug collisions.

    The order ticket resolves a play by market slug, so an agent play whose slug is
    already present is dropped (never silently re-pointed at a different side).
    Returns (merged list ranked like Edge's own, number of agent plays added).
    """
    taken = {str(x.get("market_slug") or "") for x in base}
    added: list[dict[str, Any]] = []
    for x in extra:
        slug = str(x.get("market_slug") or "")
        if slug and slug not in taken:
            taken.add(slug)
            added.append(x)
    merged = list(base) + added
    merged.sort(
        key=lambda x: (
            -(_num(x.get("signal_rank")) or 0.0),
            -(_num(x.get("fee_adj_ev_pct")) or 0.0),
            -(_num(x.get("value_score")) or 0.0),
        )
    )
    merged = merged[:top_n]
    for i, x in enumerate(merged, start=1):
        x["rank"] = i
    kept = {id(x) for x in merged}
    return merged, sum(1 for x in added if id(x) in kept)

# --------------------------------------------------------------------------- top level
def _comparison(leaderboard: dict[str, list[dict[str, Any]]]) -> list[dict[str, Any]]:
    """One row per sport: incumbent plus the best row from each agent (dev walk-forward)."""
    out: list[dict[str, Any]] = []
    for sport in sorted(leaderboard):
        rows = leaderboard[sport]
        incumbent = next((r for r in rows if r["provider"] == "incumbent"), None)
        cells: dict[str, Any] = {}
        for agent in ("antigravity", "claude", "codex"):
            mine = [r for r in rows if r["agent"] == agent and r["ll"] is not None]
            if mine:
                best = min(mine, key=lambda r: r["ll"])
                cells[agent] = {k: best.get(k) for k in ("model_id", "ll", "brier", "ece", "n", "delta_ll", "delta_brier")}
            else:
                cells[agent] = None
        best_agent = None
        scored = [(a, c["ll"]) for a, c in cells.items() if c]
        if scored:
            best_agent = min(scored, key=lambda x: x[1])[0]
        out.append(
            {
                "sport": sport,
                "n": (incumbent or {}).get("n") or next((c["n"] for c in cells.values() if c), None),
                "incumbent": ({k: incumbent.get(k) for k in ("model_id", "ll", "brier", "ece")} if incumbent else None),
                "agents": cells,
                "best_agent": best_agent,
            }
        )
    return out


def build_agent_models(
    *,
    by_model_clean: dict[str, Any] | None = None,
    model_configs: list[dict[str, Any]] | None = None,
    model_plays: list[dict[str, Any]] | None = None,
    clean_summary: dict[str, Any] | None = None,
    reports_dir: Path | str | None = None,
    shared_dir: Path | str | None = None,
    live_counts: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Assemble the three-agent payload. Never raises."""
    shared = Path(shared_dir) if shared_dir else DEFAULT_SHARED_DIR
    reports = Path(reports_dir) if reports_dir else Path("data/reports")
    sources: list[dict[str, Any]] = []

    brief_path = shared / "shared_brief.md"
    leaderboard: dict[str, list[dict[str, Any]]] = {}
    try:
        leaderboard = parse_leaderboard(brief_path.read_text(encoding="utf-8"))
        sources.append(_source("lab_leaderboard", brief_path, bool(leaderboard), "" if leaderboard else "no leaderboard rows parsed"))
    except OSError:
        sources.append(_source("lab_leaderboard", brief_path, False, "Quant Lab shared state not readable from this service"))

    agents: list[dict[str, Any]] = []
    try:
        agents.append(build_antigravity(by_model_clean, model_configs, model_plays, clean_summary, leaderboard))
    except Exception as exc:  # noqa: BLE001 - dashboard must never fail on this panel
        agents.append({"id": "antigravity", **AGENT_META["antigravity"], "models": [], "plays": [], "plays_total": 0, "record": None, "lab_rows": [], "notes": [f"build error: {exc}"]})
    try:
        claude, src = build_claude(reports, leaderboard)
        agents.append(claude)
        sources.append(src)
    except Exception as exc:  # noqa: BLE001
        agents.append({"id": "claude", **AGENT_META["claude"], "models": [], "plays": [], "plays_total": 0, "record": None, "lab_rows": [], "notes": [f"build error: {exc}"]})
    try:
        agents.append(build_codex(shared, leaderboard))
    except Exception as exc:  # noqa: BLE001
        agents.append({"id": "codex", **AGENT_META["codex"], "models": [], "plays": [], "plays_total": 0, "record": None, "lab_rows": [], "notes": [f"build error: {exc}"]})

    counts = live_counts or {}
    for a in agents:
        n = counts.get(a["id"])
        if n is None:
            n = a.get("plays_total", 0) if a["id"] == "antigravity" else 0
        a["live_in_edge"] = int(n)
        if a["id"] == "claude" and n:
            a["status"], a["status_label"] = "LIVE_IN_EDGE", "Live in Edge"

    return {
        "generated_utc": _utc_now(),
        "read_only": True,
        "agents": agents,
        "comparison": _comparison(leaderboard),
        "sources": sources,
        "disclaimer": "Read-only research view. Probabilities and edges are model outputs, not recommendations.",
    }
