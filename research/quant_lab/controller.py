"""Shared Quant Controller & Persistent Serialized AI Research Runtime (Quant Lab V2).

Coordinates three independently operating AI research agents on `seeker-02`
(`openai`, `claude`, `gemini`) across 12 sport model families (NFL, NCAAB, NBA, NHL):

  - Strict serialized execution (`fcntl.flock` + RAM headroom guard) so co-hosted
    Corpus HQ, PostgreSQL, OpenClaw, and live Polymarket services are never starved.
  - Persistent SQLite-backed job queue with heartbeat tracking & automatic crash recovery.
  - Provider-isolated rate-limit exponential backoff (a 429 on one provider never stalls
    the other two).
  - Hard per-provider daily & monthly USD spending limits + global kill-switch (`STOP`).
  - Zero access to trading credentials; forces `POLYMARKET_LIVE_TRADING=0` and strips
    accidental billing-override keys (e.g. `ANTHROPIC_API_KEY` when Claude uses subscription).
  - Never auto-promotes models or pushes directly to `main` / `deploy/prod`.
"""

from __future__ import annotations

import fcntl
import json
import os
import re
import shutil
import sqlite3
import subprocess
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping, Sequence

PROVIDERS: tuple[str, ...] = ("openai", "claude", "gemini")
SPORTS: tuple[str, ...] = ("NFL", "NCAAB", "NBA", "NHL")
PROVIDER_ROLES: dict[str, dict[str, str]] = {
    "openai": {
        "display_name": "OpenAI Quant",
        "cli_binary": "codex",
        "responsibilities": "Independent models, statistical research and calibration",
        "peer_reviewer_for": "claude",
    },
    "claude": {
        "display_name": "Claude Quant",
        "cli_binary": "claude",
        "responsibilities": "Independent models, feature engineering and optimization",
        "peer_reviewer_for": "gemini",
    },
    "gemini": {
        "display_name": "Gemini Quant",
        "cli_binary": "gemini",
        "responsibilities": "Independent models, research and infrastructure coordination",
        "peer_reviewer_for": "openai",
    },
}

RATE_LIMIT_PATTERNS: tuple[str, ...] = (
    "429",
    "rate limit",
    "rate_limit",
    "too many requests",
    "quota exceeded",
    "resource_exhausted",
    "overloaded",
    "529",
    "retry-after",
)

FORBIDDEN_ENV_KEYS: frozenset[str] = frozenset(
    {
        "POLYMARKET_KEY_ID",
        "POLYMARKET_SECRET_KEY",
        "POLYMARKET_LIVE_TRADING",
        "POLYMARKET_PRIVATE_KEY",
        "KALSHI_API_KEY",
        "KALSHI_PRIVATE_KEY",
    }
)


def _utc_now(now_utc: datetime | None = None) -> datetime:
    return (now_utc or datetime.now(timezone.utc)).astimezone(timezone.utc)


def _iso(dt: datetime | None) -> str | None:
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ") if dt is not None else None


def _parse_iso(val: str | None) -> datetime | None:
    if not val:
        return None
    try:
        return datetime.fromisoformat(str(val).replace("Z", "+00:00")).astimezone(timezone.utc)
    except Exception:
        return None


def classify_error_rate_limit(exit_code: int, stderr: str, stdout: str = "") -> bool:
    """Detect provider HTTP 429 / quota / overloaded rate-limit signals."""
    if exit_code == 0:
        return False
    blob = f"{stderr}\n{stdout}".lower()
    return any(pat in blob for pat in RATE_LIMIT_PATTERNS)


def compute_backoff_seconds(attempt: int, base_sec: int = 120, max_sec: int = 3600) -> int:
    """Deterministic exponential backoff capped at `max_sec`."""
    exp = max(0, int(attempt) - 1)
    return min(int(max_sec), int(base_sec) * (2 ** exp))


@dataclass(frozen=True)
class SpendLimits:
    """Hard USD spending caps enforced before every paid provider run."""

    daily_per_provider_usd: dict[str, float] = field(
        default_factory=lambda: {"openai": 10.0, "claude": 10.0, "gemini": 10.0}
    )
    monthly_per_provider_usd: dict[str, float] = field(
        default_factory=lambda: {"openai": 150.0, "claude": 150.0, "gemini": 150.0}
    )
    global_daily_usd: float = 25.0


@dataclass(frozen=True)
class ProviderRunResult:
    """Structured outcome returned by a provider worker adapter."""

    ok: bool
    exit_code: int
    duration_sec: float
    summary: str
    stdout: str = ""
    stderr: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    estimated_cost_usd: float = 0.0
    auth_mode: str = "subscription"  # "subscription" | "api_key" | "dry_run"
    model_name: str = ""
    changed_files: tuple[str, ...] = ()
    rate_limited: bool = False


class SpendTracker:
    """Append-only usage ledger enforcing hard daily & monthly spending circuit breakers."""

    def __init__(self, ledger_path: Path, limits: SpendLimits | None = None) -> None:
        self.ledger_path = Path(ledger_path)
        self.limits = limits or SpendLimits()

    def record_usage(
        self,
        *,
        provider: str,
        job_id: str,
        task_id: str,
        sport: str,
        result: ProviderRunResult,
        now_utc: datetime | None = None,
    ) -> dict[str, Any]:
        ts = _utc_now(now_utc)
        rec = {
            "timestamp_utc": _iso(ts),
            "date_utc": ts.strftime("%Y-%m-%d"),
            "month_utc": ts.strftime("%Y-%m"),
            "provider": provider.lower(),
            "job_id": job_id,
            "task_id": task_id,
            "sport": sport.upper(),
            "auth_mode": result.auth_mode,
            "model_name": result.model_name,
            "input_tokens": int(result.input_tokens),
            "output_tokens": int(result.output_tokens),
            "estimated_cost_usd": round(float(result.estimated_cost_usd), 6),
            "duration_sec": round(float(result.duration_sec), 2),
            "ok": bool(result.ok),
            "rate_limited": bool(result.rate_limited),
        }
        self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
        with self.ledger_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, sort_keys=True) + "\n")
        return rec

    def load_rows(self) -> list[dict[str, Any]]:
        if not self.ledger_path.exists():
            return []
        return [
            json.loads(line)
            for line in self.ledger_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

    def summary(self, now_utc: datetime | None = None) -> dict[str, Any]:
        ts = _utc_now(now_utc)
        day_k = ts.strftime("%Y-%m-%d")
        mon_k = ts.strftime("%Y-%m")
        rows = self.load_rows()

        by_provider: dict[str, dict[str, Any]] = {}
        global_today = 0.0
        global_month = 0.0

        for p in PROVIDERS:
            p_rows = [r for r in rows if r.get("provider") == p]
            d_cost = sum(float(r.get("estimated_cost_usd") or 0.0) for r in p_rows if r.get("date_utc") == day_k)
            m_cost = sum(float(r.get("estimated_cost_usd") or 0.0) for r in p_rows if r.get("month_utc") == mon_k)
            d_tok_in = sum(int(r.get("input_tokens") or 0) for r in p_rows if r.get("date_utc") == day_k)
            d_tok_out = sum(int(r.get("output_tokens") or 0) for r in p_rows if r.get("date_utc") == day_k)
            d_cap = float(self.limits.daily_per_provider_usd.get(p, 10.0))
            m_cap = float(self.limits.monthly_per_provider_usd.get(p, 150.0))
            global_today += d_cost
            global_month += m_cost
            by_provider[p] = {
                "today_usd": round(d_cost, 4),
                "daily_cap_usd": round(d_cap, 2),
                "month_usd": round(m_cost, 4),
                "monthly_cap_usd": round(m_cap, 2),
                "today_input_tokens": d_tok_in,
                "today_output_tokens": d_tok_out,
                "runs_today": sum(1 for r in p_rows if r.get("date_utc") == day_k),
                "budget_exceeded": (d_cost >= d_cap) or (m_cost >= m_cap),
            }

        return {
            "as_of_utc": _iso(ts),
            "global_today_usd": round(global_today, 4),
            "global_daily_cap_usd": round(float(self.limits.global_daily_usd), 2),
            "global_month_usd": round(global_month, 4),
            "global_budget_exceeded": global_today >= float(self.limits.global_daily_usd),
            "by_provider": by_provider,
        }

    def check_budget_allowed(self, provider: str, now_utc: datetime | None = None) -> tuple[bool, str | None]:
        s = self.summary(now_utc=now_utc)
        if s["global_budget_exceeded"]:
            return False, f"GLOBAL_DAILY_CAP_EXCEEDED (${s['global_today_usd']:.2f} >= ${s['global_daily_cap_usd']:.2f})"
        ps = s["by_provider"].get(provider.lower(), {})
        if ps.get("today_usd", 0.0) >= ps.get("daily_cap_usd", 0.0):
            return False, f"{provider.upper()}_DAILY_CAP_EXCEEDED (${ps['today_usd']:.2f} >= ${ps['daily_cap_usd']:.2f})"
        if ps.get("month_usd", 0.0) >= ps.get("monthly_cap_usd", 0.0):
            return False, f"{provider.upper()}_MONTHLY_CAP_EXCEEDED (${ps['month_usd']:.2f} >= ${ps['monthly_cap_usd']:.2f})"
        return True, None


def sanitize_worker_env(
    base_env: Mapping[str, str],
    *,
    provider: str,
    auth_mode: str = "subscription",
    provider_home: Path | None = None,
) -> dict[str, str]:
    """Build sanitized subprocess env: strips ALL trading keys and prevents accidental API-key billing."""
    clean = {k: v for k, v in base_env.items() if k not in FORBIDDEN_ENV_KEYS}
    clean["POLYMARKET_LIVE_TRADING"] = "0"
    clean["OMP_NUM_THREADS"] = "2"
    clean["OPENBLAS_NUM_THREADS"] = "2"
    clean["MKL_NUM_THREADS"] = "2"
    if provider_home is not None:
        clean["HOME"] = str(provider_home)

    # Critical safety rule verified Dec 2026:
    # In `claude -p` headless mode, a stray ANTHROPIC_API_KEY overrides Claude subscription login
    # and bills API rates! Strip it automatically whenever auth_mode == "subscription".
    if provider.lower() == "claude" and auth_mode.lower() == "subscription":
        clean.pop("ANTHROPIC_API_KEY", None)
    if provider.lower() == "openai" and auth_mode.lower() == "subscription":
        clean.pop("OPENAI_API_KEY", None)
        clean.pop("CODEX_API_KEY", None)
    return clean


class ProviderAdapter:
    """Base non-interactive CLI adapter for a Quant Lab V2 provider worker."""

    provider: str = ""
    cli_binary: str = ""

    def __init__(self, *, auth_mode: str = "subscription", timeout_sec: int = 900) -> None:
        self.auth_mode = auth_mode
        self.timeout_sec = int(timeout_sec)

    def build_command(self, prompt: str, workspace_dir: Path) -> list[str]:
        raise NotImplementedError

    def is_cli_installed(self) -> bool:
        return shutil.which(self.cli_binary) is not None

    def _parse_usage(self, stdout: str) -> tuple[int, int, float]:
        """Best-effort parse of token counts / reported cost from provider JSON stdout."""
        in_tok = out_tok = 0
        cost = 0.0
        txt = stdout.strip()
        if not txt:
            return 0, 0, 0.0
        # Codex streams JSONL lines; Claude & Gemini emit a single JSON document
        candidates: list[dict[str, Any]] = []
        try:
            obj = json.loads(txt)
            if isinstance(obj, dict):
                candidates.append(obj)
        except Exception:
            for line in txt.splitlines():
                line = line.strip()
                if line.startswith("{") and line.endswith("}"):
                    try:
                        obj = json.loads(line)
                        if isinstance(obj, dict):
                            candidates.append(obj)
                    except Exception:
                        pass
        for obj in candidates:
            u = obj.get("usage")
            if isinstance(u, dict):
                in_tok = max(in_tok, int(u.get("input_tokens") or 0))
                out_tok = max(out_tok, int(u.get("output_tokens") or 0))
            if self.auth_mode != "subscription" and obj.get("total_cost_usd") is not None:
                try:
                    cost = max(cost, float(obj["total_cost_usd"]))
                except Exception:
                    pass
        return in_tok, out_tok, cost

    def run_task(self, *, prompt: str, workspace_dir: Path, provider_home: Path | None = None) -> ProviderRunResult:
        cmd = self.build_command(prompt, workspace_dir)
        env = sanitize_worker_env(
            os.environ, provider=self.provider, auth_mode=self.auth_mode, provider_home=provider_home
        )
        t0 = time.monotonic()
        try:
            proc = subprocess.run(
                cmd,
                cwd=str(workspace_dir),
                env=env,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=self.timeout_sec,
                check=False,
            )
            dur = time.monotonic() - t0
            rl = classify_error_rate_limit(proc.returncode, proc.stderr, proc.stdout)
            in_tok, out_tok, cost = self._parse_usage(proc.stdout)
            return ProviderRunResult(
                ok=(proc.returncode == 0),
                exit_code=proc.returncode,
                duration_sec=dur,
                summary=(proc.stdout.strip()[:400] if proc.returncode == 0 else proc.stderr.strip()[:400]),
                stdout=proc.stdout[:4000],
                stderr=proc.stderr[:2000],
                input_tokens=in_tok,
                output_tokens=out_tok,
                estimated_cost_usd=cost,
                auth_mode=self.auth_mode,
                rate_limited=rl,
            )
        except subprocess.TimeoutExpired:
            return ProviderRunResult(
                ok=False,
                exit_code=124,
                duration_sec=time.monotonic() - t0,
                summary=f"TIMEOUT after {self.timeout_sec}s",
                stderr="TimeoutExpired",
                auth_mode=self.auth_mode,
            )


class ClaudeQuantAdapter(ProviderAdapter):
    provider = "claude"
    cli_binary = "claude"

    def build_command(self, prompt: str, workspace_dir: Path) -> list[str]:
        return [
            "claude",
            "-p",
            prompt,
            "--output-format",
            "json",
            "--allowedTools",
            "Read,Edit,Write,Bash(python3 *),Bash(git status*),Bash(git diff*),Bash(git add research/providers/claude/*)",
        ]


class OpenAIQuantAdapter(ProviderAdapter):
    provider = "openai"
    cli_binary = "codex"

    def build_command(self, prompt: str, workspace_dir: Path) -> list[str]:
        return [
            "codex",
            "exec",
            "--cd",
            str(workspace_dir),
            "--json",
            "--skip-git-repo-check",
            prompt,
        ]


class GeminiQuantAdapter(ProviderAdapter):
    provider = "gemini"
    cli_binary = "gemini"

    def build_command(self, prompt: str, workspace_dir: Path) -> list[str]:
        return [
            "gemini",
            "-p",
            prompt,
            "-o",
            "json",
        ]


def collect_server_health(
    *,
    root_path: Path = Path("/"),
    meminfo_path: Path = Path("/proc/meminfo"),
    loadavg_path: Path = Path("/proc/loadavg"),
) -> dict[str, Any]:
    """Read-only host telemetry (CPU load, RAM, disk, CLI presence — zero credentials)."""
    mem_total_mb = None
    mem_avail_mb = None
    if meminfo_path.exists():
        try:
            txt = meminfo_path.read_text(encoding="utf-8")
            m_tot = re.search(r"MemTotal:\s+(\d+)\s+kB", txt)
            m_av = re.search(r"MemAvailable:\s+(\d+)\s+kB", txt)
            if m_tot:
                mem_total_mb = round(int(m_tot.group(1)) / 1024.0, 1)
            if m_av:
                mem_avail_mb = round(int(m_av.group(1)) / 1024.0, 1)
        except Exception:
            pass

    load_1m = load_5m = load_15m = None
    if loadavg_path.exists():
        try:
            parts = loadavg_path.read_text(encoding="utf-8").split()
            load_1m, load_5m, load_15m = float(parts[0]), float(parts[1]), float(parts[2])
        except Exception:
            pass

    disk = shutil.disk_usage(str(root_path if root_path.exists() else Path("/")))
    cli_detected = {
        p: (shutil.which(PROVIDER_ROLES[p]["cli_binary"]) is not None)
        for p in PROVIDERS
    }
    return {
        "checked_utc": _iso(_utc_now()),
        "cpu_cores": os.cpu_count() or 1,
        "load_1m": load_1m,
        "load_5m": load_5m,
        "load_15m": load_15m,
        "mem_total_mb": mem_total_mb,
        "mem_available_mb": mem_avail_mb,
        "mem_used_pct": round((1.0 - (mem_avail_mb / mem_total_mb)) * 100.0, 1)
        if (mem_total_mb and mem_avail_mb is not None and mem_total_mb > 0)
        else None,
        "disk_total_gb": round(disk.total / (1024 ** 3), 1),
        "disk_free_gb": round(disk.free / (1024 ** 3), 1),
        "disk_used_pct": round((disk.used / disk.total) * 100.0, 1) if disk.total > 0 else None,
        "cli_detected": cli_detected,
        "quant_lab_slice_mem_cap_mb": 1536,
        "live_trading": "Disabled",
    }


class SharedQuantController:
    """Persistent, serialized multi-provider controller with crash recovery, backoff & budget caps."""

    def __init__(
        self,
        state_dir: Path,
        *,
        workspaces_dir: Path | None = None,
        homes_dir: Path | None = None,
        spend_limits: SpendLimits | None = None,
        min_available_ram_mb: float = 1200.0,
        stale_heartbeat_sec: int = 1800,
        base_rate_limit_backoff_sec: int = 120,
        adapters: Mapping[str, ProviderAdapter] | None = None,
        health_probe: Callable[[], dict[str, Any]] | None = None,
    ) -> None:
        self.state_dir = Path(state_dir)
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.workspaces_dir = Path(workspaces_dir) if workspaces_dir else (self.state_dir / "workspaces")
        self.homes_dir = Path(homes_dir) if homes_dir else (self.state_dir.parent / "home")
        self.db_path = self.state_dir / "controller.sqlite3"
        self.lock_path = self.state_dir / "serial_worker.lock"
        self.kill_switch_path = self.state_dir / "STOP"
        self.status_path = self.state_dir / "controller_status.json"
        self.log_path = self.state_dir / "controller_events.jsonl"

        self.spend = SpendTracker(self.state_dir / "usage_ledger.jsonl", limits=spend_limits)
        self.min_available_ram_mb = float(min_available_ram_mb)
        self.stale_heartbeat_sec = int(stale_heartbeat_sec)
        self.base_rate_limit_backoff_sec = int(base_rate_limit_backoff_sec)
        self.health_probe = health_probe or collect_server_health
        self.adapters: dict[str, ProviderAdapter] = dict(
            adapters
            or {
                "openai": OpenAIQuantAdapter(),
                "claude": ClaudeQuantAdapter(),
                "gemini": GeminiQuantAdapter(),
            }
        )
        self._init_db()

    def _detect_provider_auth(self, provider: str) -> tuple[bool, str]:
        """Check non-secret credential file existence only (NEVER reads secret values)."""
        p = provider.lower()
        hdir = self.homes_dir / p
        if p == "openai" and (hdir / ".codex" / "auth.json").exists():
            return True, "subscription"
        if p == "claude" and (hdir / ".claude" / ".credentials.json").exists():
            return True, "subscription"
        if p == "gemini" and (hdir / ".gemini" / "gemini-credentials.json").exists():
            return True, "oauth_google"
        return False, "awaiting_setup"

    def _conn(self) -> sqlite3.Connection:
        con = sqlite3.connect(str(self.db_path))
        con.row_factory = sqlite3.Row
        return con

    def _init_db(self) -> None:
        with self._conn() as con:
            con.executescript(
                """
                CREATE TABLE IF NOT EXISTS jobs (
                    job_id TEXT PRIMARY KEY,
                    task_id TEXT NOT NULL,
                    provider TEXT NOT NULL,
                    sport TEXT NOT NULL,
                    priority INTEGER NOT NULL DEFAULT 1,
                    prompt TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'QUEUED',
                    attempt INTEGER NOT NULL DEFAULT 0,
                    max_attempts INTEGER NOT NULL DEFAULT 3,
                    created_utc TEXT NOT NULL,
                    started_utc TEXT,
                    heartbeat_utc TEXT,
                    finished_utc TEXT,
                    next_retry_utc TEXT,
                    exit_code INTEGER,
                    summary TEXT,
                    error_text TEXT
                );
                CREATE TABLE IF NOT EXISTS provider_state (
                    provider TEXT PRIMARY KEY,
                    status TEXT NOT NULL DEFAULT 'IDLE',
                    auth_mode TEXT NOT NULL DEFAULT 'awaiting_setup',
                    cooldown_until_utc TEXT,
                    consecutive_failures INTEGER NOT NULL DEFAULT 0,
                    last_job_id TEXT,
                    last_run_utc TEXT,
                    last_error TEXT
                );
                """
            )
            for p in PROVIDERS:
                con.execute(
                    "INSERT OR IGNORE INTO provider_state (provider, status) VALUES (?, 'AWAITING_SETUP')",
                    (p,),
                )

    def _log_event(self, event: str, payload: Mapping[str, Any], now_utc: datetime | None = None) -> None:
        rec = {"utc": _iso(_utc_now(now_utc)), "event": event, **payload}
        with self.log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, sort_keys=True) + "\n")

    @contextmanager
    def _serial_lock(self) -> Iterator[None]:
        with self.lock_path.open("a+", encoding="utf-8") as fh:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)

    def enqueue_job(
        self,
        *,
        job_id: str,
        task_id: str,
        provider: str,
        sport: str,
        prompt: str,
        priority: int = 1,
        max_attempts: int = 3,
        now_utc: datetime | None = None,
    ) -> dict[str, Any]:
        prov = provider.strip().lower()
        sp = sport.strip().upper()
        if prov not in PROVIDERS:
            raise ValueError(f"Unknown provider '{provider}'")
        if sp not in (*SPORTS, "ALL", "INFRA"):
            raise ValueError(f"Unknown sport '{sport}'")
        ts = _iso(_utc_now(now_utc))
        with self._conn() as con:
            con.execute(
                """
                INSERT INTO jobs (job_id, task_id, provider, sport, priority, prompt, status, max_attempts, created_utc)
                VALUES (?, ?, ?, ?, ?, ?, 'QUEUED', ?, ?)
                """,
                (job_id, task_id, prov, sp, int(priority), prompt, int(max_attempts), ts),
            )
        self._log_event("JOB_ENQUEUED", {"job_id": job_id, "task_id": task_id, "provider": prov, "sport": sp}, now_utc)
        return self.get_job(job_id)

    def get_job(self, job_id: str) -> dict[str, Any]:
        with self._conn() as con:
            row = con.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
            if not row:
                raise KeyError(f"Unknown job_id '{job_id}'")
            return dict(row)

    def list_jobs(self, status: str | None = None) -> list[dict[str, Any]]:
        with self._conn() as con:
            if status:
                rows = con.execute(
                    "SELECT * FROM jobs WHERE status = ? ORDER BY priority ASC, created_utc ASC",
                    (status.upper(),),
                ).fetchall()
            else:
                rows = con.execute("SELECT * FROM jobs ORDER BY priority ASC, created_utc ASC").fetchall()
            return [dict(r) for r in rows]

    def recover_stale_jobs(self, now_utc: datetime | None = None) -> list[str]:
        """Recover crashed RUNNING jobs whose heartbeat exceeded `stale_heartbeat_sec`."""
        now = _utc_now(now_utc)
        recovered: list[str] = []
        with self._conn() as con:
            rows = con.execute("SELECT * FROM jobs WHERE status = 'RUNNING'").fetchall()
            for r in rows:
                hb = _parse_iso(r["heartbeat_utc"] or r["started_utc"])
                if hb is None or (now - hb).total_seconds() <= self.stale_heartbeat_sec:
                    continue
                next_attempt = int(r["attempt"])
                if next_attempt >= int(r["max_attempts"]):
                    con.execute(
                        "UPDATE jobs SET status='FAILED_MAX_RETRIES', finished_utc=?, error_text=? WHERE job_id=?",
                        (_iso(now), "Recovered stale job exceeded max_attempts", r["job_id"]),
                    )
                else:
                    con.execute(
                        "UPDATE jobs SET status='QUEUED', next_retry_utc=?, error_text=? WHERE job_id=?",
                        (_iso(now), "Recovered after stale heartbeat / crash", r["job_id"]),
                    )
                con.execute(
                    "UPDATE provider_state SET status='IDLE', last_error=? WHERE provider=?",
                    ("Recovered stale job", r["provider"]),
                )
                recovered.append(r["job_id"])
                self._log_event("JOB_RECOVERED", {"job_id": r["job_id"], "provider": r["provider"]}, now)
        return recovered

    def _select_next_runnable_job(self, now: datetime) -> tuple[dict[str, Any] | None, list[str]]:
        """Pick highest-priority QUEUED job whose provider is neither in cooldown nor over budget."""
        skipped: list[str] = []
        with self._conn() as con:
            jobs = con.execute(
                "SELECT * FROM jobs WHERE status = 'QUEUED' ORDER BY priority ASC, created_utc ASC"
            ).fetchall()
            pstates = {r["provider"]: dict(r) for r in con.execute("SELECT * FROM provider_state").fetchall()}

        for j in jobs:
            prov = j["provider"]
            nrt = _parse_iso(j["next_retry_utc"])
            if nrt is not None and nrt > now:
                skipped.append(f"{j['job_id']}:retry_wait")
                continue

            cd_until = _parse_iso(pstates.get(prov, {}).get("cooldown_until_utc"))
            if cd_until is not None and cd_until > now:
                skipped.append(f"{j['job_id']}:{prov}_cooldown")
                continue

            allowed, reason = self.spend.check_budget_allowed(prov, now_utc=now)
            if not allowed:
                with self._conn() as con:
                    con.execute(
                        "UPDATE provider_state SET status='BUDGET_CAPPED', last_error=? WHERE provider=?",
                        (reason, prov),
                    )
                skipped.append(f"{j['job_id']}:{reason}")
                continue

            return dict(j), skipped
        return None, skipped

    def run_next_job(self, now_utc: datetime | None = None) -> dict[str, Any]:
        """Execute at most ONE queued research job serially with RAM guard, budget cap & recovery."""
        now = _utc_now(now_utc)
        with self._serial_lock():
            recovered = self.recover_stale_jobs(now_utc=now)

            if self.kill_switch_path.exists():
                self._log_event("KILL_SWITCH_ACTIVE", {"path": str(self.kill_switch_path)}, now)
                res = {"action": "HALTED_KILL_SWITCH", "recovered_jobs": recovered}
                self.write_status_snapshot(now_utc=now)
                return res

            health = self.health_probe()
            avail_mb = health.get("mem_available_mb")
            if avail_mb is not None and float(avail_mb) < self.min_available_ram_mb:
                self._log_event(
                    "DEFERRED_LOW_RAM",
                    {"mem_available_mb": avail_mb, "min_required_mb": self.min_available_ram_mb},
                    now,
                )
                self.write_status_snapshot(now_utc=now, health_override=health)
                return {
                    "action": "DEFERRED_LOW_RAM",
                    "mem_available_mb": avail_mb,
                    "recovered_jobs": recovered,
                }

            job, skipped = self._select_next_runnable_job(now)
            if job is None:
                self.write_status_snapshot(now_utc=now, health_override=health)
                return {"action": "IDLE", "skipped": skipped, "recovered_jobs": recovered}

            jid = job["job_id"]
            prov = job["provider"]
            attempt = int(job["attempt"]) + 1
            ws_dir = self.workspaces_dir / prov
            ws_dir.mkdir(parents=True, exist_ok=True)

            with self._conn() as con:
                con.execute(
                    "UPDATE jobs SET status='RUNNING', attempt=?, started_utc=?, heartbeat_utc=? WHERE job_id=?",
                    (attempt, _iso(now), _iso(now), jid),
                )
                con.execute(
                    "UPDATE provider_state SET status='RUNNING', last_job_id=?, last_run_utc=? WHERE provider=?",
                    (jid, _iso(now), prov),
                )
            self._log_event("JOB_STARTED", {"job_id": jid, "provider": prov, "attempt": attempt}, now)

            adapter = self.adapters[prov]
            prov_home = self.homes_dir / prov
            run_res = adapter.run_task(
                prompt=job["prompt"],
                workspace_dir=ws_dir,
                provider_home=prov_home if prov_home.exists() else None,
            )
            end_dt = _utc_now(now_utc) if now_utc is not None else _utc_now()

            self.spend.record_usage(
                provider=prov,
                job_id=jid,
                task_id=job["task_id"],
                sport=job["sport"],
                result=run_res,
                now_utc=end_dt,
            )

            with self._conn() as con:
                if run_res.ok:
                    con.execute(
                        "UPDATE jobs SET status='COMPLETED', finished_utc=?, exit_code=?, summary=?, error_text=NULL WHERE job_id=?",
                        (_iso(end_dt), run_res.exit_code, run_res.summary, jid),
                    )
                    con.execute(
                        "UPDATE provider_state SET status='READY', auth_mode=?, cooldown_until_utc=NULL, consecutive_failures=0, last_error=NULL WHERE provider=?",
                        (run_res.auth_mode, prov),
                    )
                    final_action = "COMPLETED"
                elif run_res.rate_limited:
                    backoff_s = compute_backoff_seconds(attempt, base_sec=self.base_rate_limit_backoff_sec)
                    retry_dt = end_dt + timedelta(seconds=backoff_s)
                    new_st = "FAILED_MAX_RETRIES" if attempt >= int(job["max_attempts"]) else "QUEUED"
                    con.execute(
                        "UPDATE jobs SET status=?, next_retry_utc=?, exit_code=?, error_text=? WHERE job_id=?",
                        (new_st, _iso(retry_dt), run_res.exit_code, f"RATE_LIMITED (backoff {backoff_s}s): {run_res.stderr[:200]}", jid),
                    )
                    con.execute(
                        "UPDATE provider_state SET status='COOLDOWN', cooldown_until_utc=?, consecutive_failures=consecutive_failures+1, last_error=? WHERE provider=?",
                        (_iso(retry_dt), f"Rate-limited; retry at {_iso(retry_dt)}", prov),
                    )
                    final_action = "RATE_LIMITED_BACKOFF"
                else:
                    new_st = "FAILED_MAX_RETRIES" if attempt >= int(job["max_attempts"]) else "QUEUED"
                    retry_dt = end_dt + timedelta(seconds=60)
                    con.execute(
                        "UPDATE jobs SET status=?, finished_utc=?, next_retry_utc=?, exit_code=?, error_text=? WHERE job_id=?",
                        (new_st, _iso(end_dt) if new_st == "FAILED_MAX_RETRIES" else None, _iso(retry_dt), run_res.exit_code, run_res.stderr[:300] or run_res.summary, jid),
                    )
                    con.execute(
                        "UPDATE provider_state SET status='ERROR', consecutive_failures=consecutive_failures+1, last_error=? WHERE provider=?",
                        (run_res.stderr[:200] or run_res.summary, prov),
                    )
                    final_action = new_st

            self._log_event(
                f"JOB_{final_action}",
                {"job_id": jid, "provider": prov, "attempt": attempt, "cost_usd": run_res.estimated_cost_usd},
                end_dt,
            )
            self.write_status_snapshot(now_utc=end_dt, health_override=health)
            return {
                "action": final_action,
                "job_id": jid,
                "provider": prov,
                "attempt": attempt,
                "recovered_jobs": recovered,
                "skipped": skipped,
            }

    def write_status_snapshot(
        self,
        *,
        now_utc: datetime | None = None,
        health_override: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Write read-only telemetry JSON consumed by the Quant Lab Command Center dashboard."""
        now = _utc_now(now_utc)
        health = health_override or self.health_probe()
        spend_sum = self.spend.summary(now_utc=now)
        with self._conn() as con:
            p_rows = {r["provider"]: dict(r) for r in con.execute("SELECT * FROM provider_state").fetchall()}
            j_rows = [dict(r) for r in con.execute("SELECT * FROM jobs ORDER BY created_utc DESC LIMIT 100").fetchall()]

        agents: dict[str, dict[str, Any]] = {}
        for p in PROVIDERS:
            pr = p_rows.get(p, {})
            cli_ok = bool((health.get("cli_detected") or {}).get(p, False))
            auth_ok, det_auth_mode = self._detect_provider_auth(p)
            raw_st = str(pr.get("status") or "AWAITING_SETUP")
            eff_auth = pr.get("auth_mode") or "awaiting_setup"
            if eff_auth == "awaiting_setup" and auth_ok:
                eff_auth = det_auth_mode
            if raw_st == "AWAITING_SETUP":
                if cli_ok and auth_ok:
                    raw_st = "READY"
                    label = "Ready / Idle"
                    running_txt = "(Authenticated)"
                elif cli_ok:
                    label = "CLI detected"
                    running_txt = "(Not running)"
                else:
                    label = "Awaiting server setup" if p == "gemini" else "Awaiting setup"
                    running_txt = "(Not running)"
            elif raw_st == "RUNNING":
                label = "Running"
                running_txt = "(Active)"
            elif raw_st == "COOLDOWN":
                label = "Rate-limited cooldown"
                running_txt = "(Paused)"
            elif raw_st == "BUDGET_CAPPED":
                label = "Budget cap reached"
                running_txt = "(Paused)"
            elif raw_st == "READY":
                label = "Ready / Idle"
                running_txt = "(Idle)"
            else:
                label = raw_st.replace("_", " ").title()
                running_txt = "(Not running)"

            agents[p] = {
                "provider": p,
                "display_name": PROVIDER_ROLES[p]["display_name"],
                "responsibilities": PROVIDER_ROLES[p]["responsibilities"],
                "peer_reviewer_for": PROVIDER_ROLES[p]["peer_reviewer_for"],
                "cli_binary": PROVIDER_ROLES[p]["cli_binary"],
                "cli_detected": cli_ok,
                "status_code": raw_st,
                "status_label": label,
                "running_label": running_txt,
                "auth_mode": eff_auth,
                "cooldown_until_utc": pr.get("cooldown_until_utc"),
                "last_job_id": pr.get("last_job_id"),
                "last_run_utc": pr.get("last_run_utc"),
                "last_error": pr.get("last_error"),
                "spend": spend_sum["by_provider"].get(p, {}),
            }

        snap = {
            "generated_utc": _iso(now),
            "kill_switch_active": self.kill_switch_path.exists(),
            "kpis": {
                "research_agents": len(PROVIDERS),
                "model_families": len(PROVIDERS) * len(SPORTS),
                "shared_servers": 1,
                "live_trading": "Disabled",
            },
            "agents": agents,
            "spend": spend_sum,
            "server_health": health,
            "recent_jobs": j_rows,
        }
        tmp = self.status_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(snap, indent=2) + "\n", encoding="utf-8")
        tmp.replace(self.status_path)
        return snap
