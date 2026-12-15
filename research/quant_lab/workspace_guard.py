"""Provider Workspace Isolation & Diff Allowlist Guard (Offline).

Enforces strict namespace isolation between Gemini, Claude, and OpenAI research
workspaces so no provider PR can:
  - Edit another provider's `research/providers/<other>/` directory
  - Modify live trading, order execution, or production serving defaults
  - Commit credential files (`.env`, keys, secrets)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

PROVIDERS: tuple[str, ...] = ("gemini", "claude", "openai")
SPORTS: tuple[str, ...] = ("NFL", "NCAAF", "NCAAB", "NBA", "NHL")
CROSS_REVIEW_MAP: dict[str, str] = {
    "claude": "openai",   # OpenAI reviews Claude
    "gemini": "claude",   # Claude reviews Gemini
    "openai": "gemini",   # Gemini reviews OpenAI
}

# Files that provider model PRs are NEVER allowed to touch
FORBIDDEN_LIVE_PATHS: tuple[str, ...] = (
    "src/betting_analyst/pm_us_trade.py",
    "src/betting_analyst/pm_us_bot.py",
    "src/betting_analyst/pm_us_paper.py",
    "src/betting_analyst/pm_us_props.py",
    "src/betting_analyst/dashboard.py",
    "src/betting_analyst/daemon_24x7.py",
    "configs/models/",
    ".env",
)

SHARED_RESEARCH_APPEND_PREFIXES: tuple[str, ...] = (
    "research/registry/",
    "research/memory/",
    "research/queue/",
)


@dataclass(frozen=True)
class DiffAuditResult:
    provider: str
    ok: bool
    violations: tuple[str, ...]
    checked_files: int


def _norm_path(p: str) -> str:
    return str(p).strip().replace("\\", "/").lstrip("./")


def validate_provider_diff(
    provider: str,
    changed_files: Iterable[str],
    *,
    allow_shared_registry_updates: bool = True,
    allow_provider_tests: bool = True,
) -> DiffAuditResult:
    """Validate that a provider research PR touches ONLY allowed isolated paths."""
    prov = str(provider or "").strip().lower()
    if prov not in PROVIDERS:
        return DiffAuditResult(
            provider=prov,
            ok=False,
            violations=(f"Unknown provider '{provider}'; must be one of {PROVIDERS}",),
            checked_files=0,
        )

    files = [_norm_path(f) for f in changed_files if str(f).strip()]
    violations: list[str] = []
    own_prefix = f"research/providers/{prov}/"
    own_test_prefix = f"tests/test_{prov}_"

    for fp in files:
        base = fp.rsplit("/", 1)[-1].lower()
        if base == ".env" or base.endswith(".env") or "secret" in base or base.endswith(".pem") or base.endswith(".key"):
            violations.append(f"Forbidden credential/secret path: {fp}")
            continue

        if any(fp == forb or fp.startswith(forb) for forb in FORBIDDEN_LIVE_PATHS):
            violations.append(f"Forbidden live/incumbent path touched by provider '{prov}': {fp}")
            continue

        if fp.startswith(own_prefix):
            continue

        if allow_shared_registry_updates and any(fp.startswith(pfx) for pfx in SHARED_RESEARCH_APPEND_PREFIXES):
            continue

        if allow_provider_tests and fp.startswith(own_test_prefix):
            continue

        if fp.startswith("research/providers/"):
            violations.append(f"Cross-provider boundary violation: '{prov}' cannot edit '{fp}'")
        else:
            violations.append(f"Path outside provider '{prov}' allowlist: {fp}")

    return DiffAuditResult(
        provider=prov,
        ok=len(violations) == 0,
        violations=tuple(violations),
        checked_files=len(files),
    )


def required_peer_reviewer(author_provider: str) -> str:
    """Return the mandatory independent peer-review provider (never the author)."""
    prov = str(author_provider or "").strip().lower()
    if prov not in CROSS_REVIEW_MAP:
        raise ValueError(f"Unknown provider '{author_provider}'")
    return CROSS_REVIEW_MAP[prov]
