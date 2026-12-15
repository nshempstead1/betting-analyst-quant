"""Quant Lab Command Center — Strictly Read-Only Multi-Provider Research Dashboard.

Serves a unified local dashboard (`127.0.0.1:8788` by default) and static HTML export
showing all 3 AI research agents (`OpenAI Quant`, `Claude Quant`, `Gemini Quant`),
12 sport model families, combined ensemble diagnostics, shared research memory,
backtesting & calibration, market microstructure research, API usage/costs, and
`seeker-02` server health.

STRICT SAFETY GUARANTEES:
  - Strictly read-only GET endpoints (`/`, `/api/command-center`, `/healthz`).
  - Zero order/trading endpoints, zero Polymarket/Kalshi keys, zero secret file reads.
  - Live trading is permanently `Disabled` in Quant Lab V2.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from research.quant_lab.controller import (
    PROVIDERS,
    PROVIDER_ROLES,
    SPORTS,
    collect_server_health,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_STATE_DIR = Path("/opt/quant-lab-v2/state")


def _read_jsonl_safe(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    try:
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    except Exception:
        return []
    return rows


def _read_json_safe(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
        return obj if isinstance(obj, dict) else {}
    except Exception:
        return {}


def build_command_center_payload(
    *,
    repo_root: Path = REPO_ROOT,
    state_dir: Path | None = None,
) -> dict[str, Any]:
    """Assemble strictly read-only Command Center JSON payload from local artifacts."""
    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    r_root = Path(repo_root)
    s_dir = Path(state_dir) if state_dir is not None else DEFAULT_STATE_DIR

    ctrl_snap = _read_json_safe(s_dir / "controller_status.json")
    health = ctrl_snap.get("server_health") or collect_server_health(root_path=r_root)
    cli_det = health.get("cli_detected") or {}

    # 3 Agent Cards (OpenAI Quant, Claude Quant, Gemini Quant)
    agents: dict[str, dict[str, Any]] = {}
    ctrl_agents = ctrl_snap.get("agents") or {}
    for p in PROVIDERS:
        if p in ctrl_agents:
            agents[p] = ctrl_agents[p]
        else:
            has_cli = bool(cli_det.get(p, False))
            if has_cli:
                st_lbl = "CLI detected"
            elif p == "gemini":
                st_lbl = "Awaiting server setup"
            else:
                st_lbl = "Awaiting setup"
            agents[p] = {
                "provider": p,
                "display_name": PROVIDER_ROLES[p]["display_name"],
                "responsibilities": PROVIDER_ROLES[p]["responsibilities"],
                "peer_reviewer_for": PROVIDER_ROLES[p]["peer_reviewer_for"],
                "cli_binary": PROVIDER_ROLES[p]["cli_binary"],
                "cli_detected": has_cli,
                "status_code": "AWAITING_SETUP",
                "status_label": st_lbl,
                "running_label": "(Not running)",
                "auth_mode": "awaiting_setup",
                "last_job_id": None,
                "last_run_utc": None,
                "last_error": None,
                "spend": {
                    "today_usd": 0.0,
                    "daily_cap_usd": 10.0,
                    "month_usd": 0.0,
                    "monthly_cap_usd": 150.0,
                    "today_input_tokens": 0,
                    "today_output_tokens": 0,
                    "runs_today": 0,
                    "budget_exceeded": False,
                },
            }

    # Registries, Memory, Queue & Incumbent Freeze (repo-committed + live runtime shared state)
    shared_dir = s_dir / "shared"
    exp_rows = _read_jsonl_safe(r_root / "research" / "registry" / "experiments.jsonl") + _read_jsonl_safe(
        shared_dir / "experiments.jsonl"
    )
    latest_exps: dict[str, dict[str, Any]] = {}
    for r in exp_rows:
        if r.get("experiment_id"):
            latest_exps[r["experiment_id"]] = r

    mod_rows = _read_jsonl_safe(r_root / "research" / "registry" / "models.jsonl") + _read_jsonl_safe(
        shared_dir / "models.jsonl"
    )
    latest_mods: dict[str, dict[str, Any]] = {}
    for r in mod_rows:
        if r.get("model_id"):
            latest_mods[r["model_id"]] = r

    findings = _read_jsonl_safe(r_root / "research" / "memory" / "findings.jsonl") + _read_jsonl_safe(
        shared_dir / "findings.jsonl"
    )
    handoffs = _read_jsonl_safe(r_root / "research" / "memory" / "handoffs.jsonl") + _read_jsonl_safe(
        shared_dir / "handoffs.jsonl"
    )

    task_rows = _read_jsonl_safe(r_root / "research" / "queue" / "tasks.jsonl") + _read_jsonl_safe(
        shared_dir / "tasks.jsonl"
    )
    latest_tasks: dict[str, dict[str, Any]] = {}
    for r in task_rows:
        if r.get("task_id"):
            latest_tasks[r["task_id"]] = r

    freeze = _read_json_safe(r_root / "configs" / "models" / "INCUMBENT_FREEZE.json")
    backtest_rep = _read_json_safe(r_root / "data" / "models" / "backtest_report.json")
    mm_replay = _read_json_safe(s_dir / "mm_integrity_replay_latest.json")
    legacy_mm = _read_json_safe(r_root / "data" / "mm" / "shadow_mm_summary.json")

    # Build Leaderboard grouped by sport (only evaluated experiments)
    leaderboard: dict[str, list[dict[str, Any]]] = {sp: [] for sp in SPORTS}
    for exp in latest_exps.values():
        dm = exp.get("dev_metrics")
        if isinstance(dm, dict) and dm.get("log_loss") is not None:
            sp = str(exp.get("sport") or "").upper()
            leaderboard.setdefault(sp, []).append(
                {
                    "experiment_id": exp.get("experiment_id"),
                    "provider": exp.get("provider"),
                    "sport": sp,
                    "version": exp.get("version"),
                    "split_id": exp.get("split_id"),
                    "status": exp.get("status"),
                    "scored_count": dm.get("scored_count"),
                    "log_loss": dm.get("log_loss"),
                    "brier": dm.get("brier"),
                    "ece": dm.get("ece"),
                    "mean_clv_cents": dm.get("mean_clv_cents"),
                    "delta_ll_vs_incumbent": (exp.get("paired_vs_incumbent") or {}).get("delta_log_loss"),
                    "delta_ll_vs_market": (exp.get("paired_vs_market") or {}).get("delta_log_loss"),
                }
            )
    for sp, items in leaderboard.items():
        items.sort(key=lambda x: (x["log_loss"], x["brier"] if x["brier"] is not None else 9.9))
        for i, row in enumerate(items, start=1):
            row["rank"] = i

    ensemble_eval = _read_json_safe(s_dir / "ensemble_latest.json")
    spend = ctrl_snap.get("spend") or {
        "as_of_utc": now_iso,
        "global_today_usd": 0.0,
        "global_daily_cap_usd": 25.0,
        "global_month_usd": 0.0,
        "global_budget_exceeded": False,
        "by_provider": {p: agents[p]["spend"] for p in PROVIDERS},
    }

    return {
        "generated_utc": now_iso,
        "title": "Quant Lab Command Center",
        "kpis": {
            "research_agents": len(PROVIDERS),
            "model_families": len(PROVIDERS) * len(SPORTS),
            "shared_servers": 1,
            "live_trading": "Disabled",
        },
        "kill_switch_active": bool(ctrl_snap.get("kill_switch_active", False)),
        "agents": agents,
        "leaderboard": leaderboard,
        "ensemble": ensemble_eval or None,
        "incumbents": freeze.get("active_incumbents") or {},
        "models": list(latest_mods.values()),
        "task_queue": sorted(latest_tasks.values(), key=lambda x: (x.get("priority", "P9"), x.get("task_id", ""))),
        "recent_jobs": ctrl_snap.get("recent_jobs") or [],
        "discoveries": list(reversed(findings)),
        "handoffs": list(reversed(handoffs)),
        "backtest_reference": {
            sp: {
                "oos_eval_games": (backtest_rep.get(sp) or {}).get("oos_eval_games"),
                "oos_date_range": (backtest_rep.get(sp) or {}).get("oos_date_range"),
                "has_market_benchmark": "market_benchmark" in (backtest_rep.get(sp) or {}),
            }
            for sp in SPORTS
        },
        "microstructure": {
            "evidence_based_replay": mm_replay or None,
            "legacy_snapshot_summary_hypothetical": {
                "present": bool(legacy_mm),
                "warning": "Legacy shadow ledger uses pre-A1..A10 snapshot heuristics; do NOT treat as exchange-verified fills.",
                "filled_quotes": legacy_mm.get("filled_quotes") if legacy_mm else None,
            },
        },
        "spend": spend,
        "server_health": health,
    }


COMMAND_CENTER_HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>Quant Lab Command Center — Multi-Provider Research Hub</title>
<style>
  :root {
    --bg: #0b1020; --card: #121a2f; --card2: #18233e; --border: #263455;
    --txt: #e8eefc; --muted: #93a4c8; --dim: #65769c;
    --green: #22c55e; --amber: #f59e0b; --red: #ef4444; --blue: #38bdf8; --purple: #a78bfa;
  }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: var(--bg); color: var(--txt); }
  .wrap { max-width: 1320px; margin: 0 auto; padding: 20px; }
  .hdr { display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 12px; margin-bottom: 18px; }
  .hdr h1 { margin: 0; font-size: 22px; letter-spacing: .2px; }
  .hdr-sub { color: var(--muted); font-size: 13px; margin-top: 4px; }
  .pill { display: inline-flex; align-items: center; gap: 6px; padding: 5px 11px; border-radius: 999px; font-size: 12px; font-weight: 600; border: 1px solid var(--border); background: var(--card); }
  .pill-safe { color: var(--amber); border-color: rgba(245,158,11,.45); background: rgba(245,158,11,.10); }
  .pill-ok { color: var(--green); border-color: rgba(34,197,94,.45); background: rgba(34,197,94,.10); }
  .pill-bad { color: var(--red); border-color: rgba(239,68,68,.45); background: rgba(239,68,68,.10); }
  .grid-3 { display: grid; grid-template-columns: repeat(3, 1fr); gap: 14px; margin-bottom: 14px; }
  .grid-4 { display: grid; grid-template-columns: repeat(4, 1fr); gap: 14px; margin-bottom: 18px; }
  @media (max-width: 900px) { .grid-3, .grid-4 { grid-template-columns: 1fr; } }
  .card { background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 16px; }
  .agent-name { font-size: 16px; font-weight: 700; display: flex; justify-content: space-between; align-items: center; }
  .agent-status { font-size: 14px; font-weight: 600; margin-top: 8px; }
  .agent-run { font-size: 12px; color: var(--muted); margin-top: 2px; }
  .agent-meta { font-size: 12px; color: var(--dim); margin-top: 10px; line-height: 1.5; }
  .kpi-lbl { font-size: 12px; color: var(--muted); text-transform: uppercase; letter-spacing: .5px; }
  .kpi-val { font-size: 28px; font-weight: 800; margin-top: 6px; }
  .tabs { display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 16px; border-bottom: 1px solid var(--border); padding-bottom: 10px; }
  .tab { background: var(--card); color: var(--muted); border: 1px solid var(--border); padding: 8px 13px; border-radius: 8px; cursor: pointer; font-size: 13px; font-weight: 600; }
  .tab.active { background: var(--blue); color: #061224; border-color: var(--blue); }
  .panel { display: none; }
  .panel.active { display: block; }
  table { width: 100%; border-collapse: collapse; font-size: 13px; margin-top: 10px; }
  th, td { text-align: left; padding: 9px 10px; border-bottom: 1px solid var(--border); }
  th { color: var(--muted); font-size: 11px; text-transform: uppercase; letter-spacing: .4px; }
  .tag { display: inline-block; padding: 2px 7px; border-radius: 6px; font-size: 11px; font-weight: 600; background: var(--card2); border: 1px solid var(--border); }
  .t-pos { color: var(--green); border-color: rgba(34,197,94,.4); }
  .t-neg { color: var(--red); border-color: rgba(239,68,68,.4); }
  .t-warn { color: var(--amber); border-color: rgba(245,158,11,.4); }
  .t-info { color: var(--blue); border-color: rgba(56,189,248,.4); }
  .empty { color: var(--muted); font-size: 13px; padding: 14px 0; }
</style>
</head>
<body>
<div class="wrap">
  <div class="hdr">
    <div>
      <h1>Quant Lab Command Center</h1>
      <div class="hdr-sub" id="hdr-sub">Unified Multi-Provider Sports Quant Research Platform (OpenAI &bull; Claude &bull; Gemini) &bull; Strictly Read-Only</div>
    </div>
    <div style="display:flex;gap:8px;align-items:center;">
      <span class="pill pill-safe">Live Trading: Disabled</span>
      <span class="pill" id="ts-pill">Loading...</span>
    </div>
  </div>

  <!-- 3 AI Research Agent Cards -->
  <div class="grid-3" id="agents-grid"></div>

  <!-- 4 Core KPI Tiles -->
  <div class="grid-4" id="kpis-grid"></div>

  <!-- 7 Command Center Views -->
  <div class="tabs" id="tab-bar">
    <button class="tab active" onclick="showTab('leaderboard', this)">Model leaderboard</button>
    <button class="tab" onclick="showTab('activity', this)">Agent activity &amp; task queue</button>
    <button class="tab" onclick="showTab('discoveries', this)">Shared research discoveries</button>
    <button class="tab" onclick="showTab('backtest', this)">Backtesting &amp; calibration</button>
    <button class="tab" onclick="showTab('microstructure', this)">Market microstructure research</button>
    <button class="tab" onclick="showTab('costs', this)">API usage &amp; operating costs</button>
    <button class="tab" onclick="showTab('health', this)">Server health &amp; resource utilization</button>
  </div>

  <div id="p-leaderboard" class="panel active card"></div>
  <div id="p-activity" class="panel card"></div>
  <div id="p-discoveries" class="panel card"></div>
  <div id="p-backtest" class="panel card"></div>
  <div id="p-microstructure" class="panel card"></div>
  <div id="p-costs" class="panel card"></div>
  <div id="p-health" class="panel card"></div>
</div>
<script>
const STATIC_DATA = __STATIC_PAYLOAD__;

function esc(s) {
  return String(s == null ? '' : s).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
}
function fmt(v, d=4) { return (v === null || v === undefined) ? 'N/A' : Number(v).toFixed(d); }

function showTab(name, btn) {
  document.querySelectorAll('.panel').forEach(p => p.classList.remove('active'));
  document.querySelectorAll('.tab').forEach(b => b.classList.remove('active'));
  const el = document.getElementById('p-' + name);
  if (el) el.classList.add('active');
  if (btn) btn.classList.add('active');
}

function renderAll(D) {
  document.getElementById('ts-pill').textContent = 'Updated ' + (D.generated_utc || 'N/A');

  // 1. Agent Cards
  const order = ['openai', 'claude', 'gemini'];
  document.getElementById('agents-grid').innerHTML = order.map(k => {
    const a = (D.agents || {})[k] || {};
    const cls = a.status_code === 'RUNNING' ? 't-pos' : (a.cli_detected ? 't-info' : 't-warn');
    const sp = a.spend || {};
    return `<div class="card">
      <div class="agent-name"><span>${esc(a.display_name || k)}</span><span class="tag ${cls}">${esc(a.cli_binary || '')}</span></div>
      <div class="agent-status">${esc(a.status_label || 'Awaiting setup')}</div>
      <div class="agent-run">${esc(a.running_label || '(Not running)')}</div>
      <div class="agent-meta">
        <div>${esc(a.responsibilities || '')}</div>
        <div>Auth: <b>${esc(a.auth_mode || 'awaiting_setup')}</b> &bull; Today: <b>$${Number(sp.today_usd||0).toFixed(2)}</b> / $${Number(sp.daily_cap_usd||10).toFixed(0)}</div>
        <div>Peer reviews: <b>${esc(a.peer_reviewer_for || '')}</b></div>
      </div>
    </div>`;
  }).join('');

  // 2. 4 Headline KPIs
  const kp = D.kpis || {};
  document.getElementById('kpis-grid').innerHTML = [
    ['Research agents', kp.research_agents ?? 3, 'var(--blue)'],
    ['Model families', kp.model_families ?? 12, 'var(--purple)'],
    ['Shared servers', kp.shared_servers ?? 1, 'var(--txt)'],
    ['Live trading', kp.live_trading || 'Disabled', 'var(--amber)'],
  ].map(([l, v, col]) => `<div class="card"><div class="kpi-lbl">${esc(l)}</div><div class="kpi-val" style="color:${col};">${esc(v)}</div></div>`).join('');

  // 3. Leaderboard + Ensemble
  const lb = D.leaderboard || {};
  const allLbRows = Object.values(lb).flat();
  const ens = D.ensemble;
  const ensHtml = ens
    ? `<div style="margin-bottom:14px;padding:12px;background:var(--card2);border-radius:8px;">
        <b>Combined Multi-Provider Ensemble (Evaluated Separately)</b> &mdash;
        Log-Loss: <b>${fmt(ens.metrics?.log_loss)}</b> &bull; Brier: <b>${fmt(ens.metrics?.brier)}</b> &bull;
        Mean Provider Disagreement SD: <b>${fmt(ens.mean_provider_disagreement_sd, 4)}</b>
       </div>`
    : `<div class="empty">Combined multi-provider ensemble will populate once at least 2 providers finish common-cohort dev evaluations.</div>`;
  const lbTbl = allLbRows.length
    ? `<table><thead><tr><th>Sport</th><th>Rank</th><th>Provider</th><th>Experiment</th><th>Split</th><th>N</th><th>Log-Loss</th><th>Brier</th><th>ECE</th><th>&Delta;LL vs Inc</th><th>&Delta;LL vs Mkt</th><th>Status</th></tr></thead><tbody>` +
      allLbRows.map(r => `<tr><td>${esc(r.sport)}</td><td>#${r.rank}</td><td>${esc(r.provider)}</td><td>${esc(r.experiment_id)}</td><td>${esc(r.split_id)}</td><td>${r.scored_count??'N/A'}</td><td>${fmt(r.log_loss)}</td><td>${fmt(r.brier)}</td><td>${fmt(r.ece)}</td><td>${fmt(r.delta_ll_vs_incumbent)}</td><td>${fmt(r.delta_ll_vs_market)}</td><td><span class="tag">${esc(r.status)}</span></td></tr>`).join('') + `</tbody></table>`
    : `<div class="empty">No challenger experiments evaluated yet. Frozen incumbents preserved and ready for Round 1 common-cohort comparisons.</div>`;
  document.getElementById('p-leaderboard').innerHTML = `<h3 style="margin:0 0 8px;">Model Leaderboard (12 Provider &times; Sport Families)</h3>${ensHtml}${lbTbl}`;

  // 4. Activity & Task Queue
  const tasks = D.task_queue || [];
  const jobs = D.recent_jobs || [];
  const tHtml = tasks.length
    ? `<table><thead><tr><th>Task ID</th><th>Priority</th><th>Sport</th><th>Title</th><th>Status</th><th>Owner</th><th>Reviewer</th></tr></thead><tbody>` +
      tasks.map(t => `<tr><td><b>${esc(t.task_id)}</b></td><td>${esc(t.priority)}</td><td>${esc(t.sport)}</td><td>${esc(t.title)}</td><td><span class="tag">${esc(t.status)}</span></td><td>${esc(t.claimed_by||'Unclaimed')}</td><td>${esc(t.reviewer_provider||'—')}</td></tr>`).join('') + `</tbody></table>`
    : `<div class="empty">No tasks in queue yet.</div>`;
  const jHtml = jobs.length
    ? `<h4 style="margin:18px 0 6px;">Recent Controller Runs &amp; Crash Recovery Log</h4><table><thead><tr><th>Job ID</th><th>Provider</th><th>Sport</th><th>Status</th><th>Attempt</th><th>Started</th><th>Error / Summary</th></tr></thead><tbody>` +
      jobs.map(j => `<tr><td>${esc(j.job_id)}</td><td>${esc(j.provider)}</td><td>${esc(j.sport)}</td><td><span class="tag">${esc(j.status)}</span></td><td>${j.attempt}/${j.max_attempts}</td><td>${esc(j.started_utc||'—')}</td><td>${esc(j.error_text||j.summary||'—')}</td></tr>`).join('') + `</tbody></table>`
    : `<div class="empty" style="margin-top:12px;">No persistent controller jobs executed yet (controller awaiting server setup &amp; approval).</div>`;
  document.getElementById('p-activity').innerHTML = `<h3 style="margin:0 0 8px;">Agent Activity &amp; Persistent Task Queue</h3>${tHtml}${jHtml}`;

  // 5. Shared Research Discoveries
  const disc = D.discoveries || [];
  const dHtml = disc.length
    ? `<table><thead><tr><th>ID</th><th>Sport</th><th>Provider</th><th>Verdict</th><th>Finding</th><th>Do-Not-Repeat</th></tr></thead><tbody>` +
      disc.map(f => {
        const cls = f.verdict === 'POSITIVE' ? 't-pos' : (f.verdict === 'LEAKAGE_ALERT' || f.verdict === 'NEGATIVE' ? 't-neg' : 't-warn');
        return `<tr><td>${esc(f.finding_id)}</td><td>${esc(f.sport)}</td><td>${esc(f.provider)}</td><td><span class="tag ${cls}">${esc(f.verdict)}</span></td><td>${esc(f.summary)}</td><td>${f.do_not_repeat ? '<span class="tag t-neg">YES</span>' : 'No'}</td></tr>`;
      }).join('') + `</tbody></table>`
    : `<div class="empty">No findings logged yet.</div>`;
  document.getElementById('p-discoveries').innerHTML = `<h3 style="margin:0 0 8px;">Shared Research Discoveries &amp; Negative Findings</h3>${dHtml}`;

  // 6. Backtesting & Calibration
  const inc = D.incumbents || {};
  const bt = D.backtest_reference || {};
  const bRows = ['NFL','NCAAB','NBA','NHL'].map(sp => {
    const i = inc[sp] || {};
    const b = bt[sp] || {};
    return `<tr><td><b>${sp}</b></td><td>${esc(i.model_id||'Frozen pending PR #5')}</td><td><code>${esc((i.sha256||'N/A').slice(0,12))}</code></td><td>${b.oos_eval_games??'N/A'}</td><td>${esc(b.oos_date_range||'N/A')}</td><td>${b.has_market_benchmark ? '<span class="tag t-pos">Yes (Closing)</span>' : '<span class="tag t-warn">Missing (Forward Capture)</span>'}</td></tr>`;
  }).join('');
  document.getElementById('p-backtest').innerHTML = `<h3 style="margin:0 0 8px;">Backtesting, Calibration &amp; Frozen Incumbent Benchmarks</h3><table><thead><tr><th>Sport</th><th>Frozen Incumbent</th><th>Config SHA-256</th><th>Committed OOS N</th><th>Date Range</th><th>Historical Market Benchmark</th></tr></thead><tbody>${bRows}</tbody></table>`;

  // 7. Market Microstructure Research
  const ms = D.microstructure || {};
  const rep = ms.evidence_based_replay;
  const leg = ms.legacy_snapshot_summary_hypothetical || {};
  const msHtml = rep
    ? `<pre style="white-space:pre-wrap;font-size:12px;background:var(--card2);padding:12px;border-radius:8px;">${esc(JSON.stringify(rep, null, 2))}</pre>`
    : `<div class="empty">No live evidence-based L2 event-tape replay run archived yet. Offline integrity engine (A1&ndash;A10) verified via deterministic fixtures; legacy shadow snapshot summary (${leg.filled_quotes ?? 'N/A'} hypothetical fills) is quarantined and never mixed with verified fills.</div>`;
  document.getElementById('p-microstructure').innerHTML = `<h3 style="margin:0 0 8px;">Market Microstructure Research (Evidence-Based vs Hypothetical)</h3>${msHtml}`;

  // 8. API Usage & Operating Costs
  const sp = D.spend || {};
  const bp = sp.by_provider || {};
  const cRows = order.map(p => {
    const x = bp[p] || {};
    return `<tr><td><b>${esc(PROVIDER_LABELS[p])}</b></td><td>${esc((D.agents[p]||{}).auth_mode||'awaiting_setup')}</td><td>$${Number(x.today_usd||0).toFixed(4)} / $${Number(x.daily_cap_usd||10).toFixed(2)}</td><td>$${Number(x.month_usd||0).toFixed(4)} / $${Number(x.monthly_cap_usd||150).toFixed(2)}</td><td>${(x.today_input_tokens||0).toLocaleString()} / ${(x.today_output_tokens||0).toLocaleString()}</td><td>${x.budget_exceeded ? '<span class="tag t-neg">CAPPED</span>' : '<span class="tag t-pos">OK</span>'}</td></tr>`;
  }).join('');
  document.getElementById('p-costs').innerHTML = `<h3 style="margin:0 0 8px;">API Usage &amp; Operating Costs (Global Today: $${Number(sp.global_today_usd||0).toFixed(2)} / $${Number(sp.global_daily_cap_usd||25).toFixed(2)})</h3><table><thead><tr><th>Agent</th><th>Auth Mode</th><th>Today / Cap</th><th>Month / Cap</th><th>Tokens In / Out</th><th>Circuit Breaker</th></tr></thead><tbody>${cRows}</tbody></table>`;

  // 9. Server Health
  const h = D.server_health || {};
  document.getElementById('p-health').innerHTML = `<h3 style="margin:0 0 8px;">Server Health &amp; Resource Utilization (seeker-02)</h3>
    <table><tbody>
      <tr><th>CPU Cores / Load (1m / 5m / 15m)</th><td>${h.cpu_cores??'N/A'} vCPU &bull; ${h.load_1m??'N/A'} / ${h.load_5m??'N/A'} / ${h.load_15m??'N/A'}</td></tr>
      <tr><th>Memory Available / Total</th><td>${h.mem_available_mb??'N/A'} MB free / ${h.mem_total_mb??'N/A'} MB total (${h.mem_used_pct??'N/A'}% used)</td></tr>
      <tr><th>Quant Lab Systemd Slice Cap</th><td>${h.quant_lab_slice_mem_cap_mb??1536} MB MemoryMax &bull; Serialized 1-worker lock (protects OpenClaw &amp; Corpus HQ)</td></tr>
      <tr><th>Disk Free / Total</th><td>${h.disk_free_gb??'N/A'} GB free / ${h.disk_total_gb??'N/A'} GB total (${h.disk_used_pct??'N/A'}% used)</td></tr>
      <tr><th>Kill Switch (/opt/quant-lab-v2/STOP)</th><td>${D.kill_switch_active ? '<span class="tag t-neg">ACTIVE (HALTED)</span>' : '<span class="tag t-pos">Clear</span>'}</td></tr>
      <tr><th>Live Trading Status</th><td><span class="tag t-warn">Disabled (Strictly Read-Only Research)</span></td></tr>
    </tbody></table>`;
}

const PROVIDER_LABELS = { openai: 'OpenAI Quant', claude: 'Claude Quant', gemini: 'Gemini Quant' };

async function boot() {
  if (STATIC_DATA) { renderAll(STATIC_DATA); return; }
  try {
    const r = await fetch('/api/command-center');
    renderAll(await r.json());
  } catch (e) {
    document.getElementById('ts-pill').textContent = 'Offline';
  }
}
boot();
if (!STATIC_DATA) setInterval(boot, 15000);
</script>
</body>
</html>
"""


def render_command_center_html(payload: dict[str, Any] | None = None) -> str:
    """Render live HTML (fetching `/api/command-center`) or static standalone HTML."""
    injected = json.dumps(payload) if payload is not None else "null"
    return COMMAND_CENTER_HTML.replace("__STATIC_PAYLOAD__", injected)


def create_command_center_server(
    *,
    host: str = "127.0.0.1",
    port: int = 8788,
    repo_root: Path = REPO_ROOT,
    state_dir: Path | None = None,
) -> ThreadingHTTPServer:
    """Create strictly read-only HTTP server for Quant Lab Command Center."""

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send(self, code: int, body: bytes, content_type: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path in {"/", "/index.html"}:
                self._send(200, render_command_center_html(None).encode("utf-8"), "text/html; charset=utf-8")
            elif self.path.startswith("/api/command-center"):
                payload = build_command_center_payload(repo_root=repo_root, state_dir=state_dir)
                self._send(200, json.dumps(payload).encode("utf-8"), "application/json; charset=utf-8")
            elif self.path == "/healthz":
                self._send(200, b'{"ok":true,"live_trading":"Disabled"}\n', "application/json")
            else:
                self._send(404, b'{"error":"not_found"}\n', "application/json")

    return ThreadingHTTPServer((host, int(port)), _Handler)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Quant Lab Command Center (Strictly Read-Only)")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8788)
    parser.add_argument("--state-dir", type=Path, default=DEFAULT_STATE_DIR)
    parser.add_argument("--export-static", type=Path, default=None)
    args = parser.parse_args(argv)

    if args.export_static is not None:
        payload = build_command_center_payload(repo_root=REPO_ROOT, state_dir=args.state_dir)
        args.export_static.parent.mkdir(parents=True, exist_ok=True)
        args.export_static.write_text(render_command_center_html(payload), encoding="utf-8")
        print(f"[Command Center] Exported static HTML -> {args.export_static}")
        return 0

    srv = create_command_center_server(host=args.host, port=args.port, repo_root=REPO_ROOT, state_dir=args.state_dir)
    print(f"[Command Center] Serving read-only Quant Lab Command Center at http://{args.host}:{args.port} (Live Trading: Disabled)")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
