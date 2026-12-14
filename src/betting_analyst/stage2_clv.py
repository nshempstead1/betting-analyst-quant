"""Stage 2: Bet Log, No-Vig CLV, Statistical Significance & Bankroll Analytics."""

from __future__ import annotations

import csv
import math
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from betting_analyst.stage1_odds import (
    american_to_decimal,
    american_to_implied_prob,
    remove_vig_multiway,
)


@dataclass(frozen=True)
class BetRecord:
    sport: str
    market: str
    bet_odds: int
    closing_odds: int
    stake: float
    won: bool
    model_prob: float
    closing_opp_odds: int | None = None
    game_id: str = ""
    placed_at: str = ""


def load_bets_csv(path: str | Path) -> list[BetRecord]:
    """Load wager history from CSV without requiring external dependencies."""
    records: list[BetRecord] = []
    with Path(path).open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            raw_opp = (row.get("closing_opp_odds") or "").strip()
            records.append(
                BetRecord(
                    sport=row["sport"].strip().upper(),
                    market=row["market"].strip(),
                    bet_odds=int(row["bet_odds"]),
                    closing_odds=int(row["closing_odds"]),
                    stake=float(row["stake"]),
                    won=row["won"].strip().lower() in {"1", "true", "yes", "w"},
                    model_prob=float(row["model_prob"]),
                    closing_opp_odds=int(raw_opp) if raw_opp else None,
                    game_id=(row.get("game_id") or "").strip(),
                    placed_at=(row.get("placed_at") or "").strip(),
                )
            )
    return records


def append_bet_record(path: str | Path, record: BetRecord) -> None:
    """Append a single BetRecord to a CSV log, creating header if needed."""
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "sport",
        "market",
        "bet_odds",
        "closing_odds",
        "closing_opp_odds",
        "stake",
        "won",
        "model_prob",
        "game_id",
        "placed_at",
    ]
    write_header = not file_path.exists() or file_path.stat().st_size == 0
    with file_path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        writer.writerow(
            {
                "sport": record.sport.upper(),
                "market": record.market,
                "bet_odds": record.bet_odds,
                "closing_odds": record.closing_odds,
                "closing_opp_odds": "" if record.closing_opp_odds is None else record.closing_opp_odds,
                "stake": record.stake,
                "won": "true" if record.won else "false",
                "model_prob": round(record.model_prob, 6),
                "game_id": record.game_id,
                "placed_at": record.placed_at,
            }
        )


def compute_clv(bet_odds: int, closing_odds: int) -> float:
    """Compute raw Closing Line Value as implied probability edge gained (in percentage points)."""
    bet_imp = american_to_implied_prob(bet_odds)
    close_imp = american_to_implied_prob(closing_odds)
    return (close_imp - bet_imp) * 100.0


def compute_novig_clv(
    bet_odds: int,
    closing_odds: int,
    closing_opp_odds: int,
    method: str = "power",
) -> float:
    """Compute sharp no-vig CLV: fair closing probability minus bet implied probability (pct pts)."""
    fair_close, _ = remove_vig_multiway([closing_odds, closing_opp_odds], method=method)
    bet_imp = american_to_implied_prob(bet_odds)
    return (fair_close[0] - bet_imp) * 100.0


def expected_roi_from_close(
    bet_odds: int,
    closing_odds: int,
    closing_opp_odds: int | None = None,
    method: str = "power",
) -> float:
    """Estimate true expected ROI (%) of a bet benchmarked against the closing market."""
    if closing_opp_odds is not None:
        fair_close_prob = remove_vig_multiway([closing_odds, closing_opp_odds], method=method)[0][0]
    else:
        # Approximate standard ~4.5% hold removal when opposite side isn't recorded
        raw = american_to_implied_prob(closing_odds)
        fair_close_prob = min(0.99, max(0.01, raw / 1.0238))
    dec_bet = american_to_decimal(bet_odds)
    return (fair_close_prob * dec_bet - 1.0) * 100.0


def summarize_bets(bets: Iterable[BetRecord]) -> dict[str, dict[str, float]]:
    """Summarize wager count, ROI %, win rate %, and average CLV % overall and by sport."""
    buckets: dict[str, list[BetRecord]] = {"ALL": []}
    for bet in bets:
        buckets["ALL"].append(bet)
        buckets.setdefault(bet.sport, []).append(bet)

    summary: dict[str, dict[str, float]] = {}
    for key, items in buckets.items():
        if not items:
            continue
        total_staked = sum(b.stake for b in items)
        net_profit = sum(
            (b.stake * (american_to_decimal(b.bet_odds) - 1.0)) if b.won else -b.stake
            for b in items
        )
        avg_clv = sum(compute_clv(b.bet_odds, b.closing_odds) for b in items) / len(items)
        avg_exp_roi = sum(
            expected_roi_from_close(b.bet_odds, b.closing_odds, b.closing_opp_odds) for b in items
        ) / len(items)
        win_rate = (sum(1 for b in items if b.won) / len(items)) * 100.0
        roi = (net_profit / total_staked) * 100.0 if total_staked else 0.0
        summary[key] = {
            "bets": float(len(items)),
            "staked": round(total_staked, 2),
            "net_profit": round(net_profit, 2),
            "roi_pct": round(roi, 2),
            "win_rate_pct": round(win_rate, 2),
            "avg_clv_pct": round(avg_clv, 2),
            "expected_clv_roi_pct": round(avg_exp_roi, 2),
        }
    return summary


def _one_sided_normal_p(z: float) -> float:
    """Upper-tail probability P(Z >= z) for standard normal Z."""
    return 0.5 * math.erfc(z / math.sqrt(2.0))


def clv_significance_report(bets: Iterable[BetRecord]) -> dict[str, float]:
    """Evaluate statistical significance of CLV and realized ROI (one-sided tests)."""
    items = list(bets)
    n = len(items)
    if n < 2:
        raise ValueError("Need at least 2 bets to compute significance statistics.")

    clvs = [
        compute_novig_clv(b.bet_odds, b.closing_odds, b.closing_opp_odds)
        if b.closing_opp_odds is not None
        else compute_clv(b.bet_odds, b.closing_odds)
        for b in items
    ]
    rois = [
        ((american_to_decimal(b.bet_odds) - 1.0) if b.won else -1.0) * 100.0
        for b in items
    ]

    mean_clv = statistics.mean(clvs)
    std_clv = statistics.stdev(clvs)
    clv_t = mean_clv / (std_clv / math.sqrt(n)) if std_clv > 0 else (math.inf if mean_clv > 0 else 0.0)
    clv_p = 0.0 if math.isinf(clv_t) else _one_sided_normal_p(clv_t)

    mean_roi = statistics.mean(rois)
    std_roi = statistics.stdev(rois)
    roi_t = mean_roi / (std_roi / math.sqrt(n)) if std_roi > 0 else 0.0
    roi_p = _one_sided_normal_p(roi_t)

    # Approximate bets needed to reach 95% confidence (z = 1.645) on realized ROI
    n_needed_roi = ((1.645 * std_roi) / mean_roi) ** 2 if mean_roi > 0 and std_roi > 0 else float("inf")

    return {
        "n_bets": float(n),
        "mean_clv_pct": round(mean_clv, 4),
        "clv_t_stat": round(clv_t, 4) if math.isfinite(clv_t) else 999.0,
        "clv_p_value": round(clv_p, 6),
        "mean_roi_pct": round(mean_roi, 4),
        "roi_t_stat": round(roi_t, 4),
        "roi_p_value": round(roi_p, 6),
        "bets_for_95pct_roi_conf": round(n_needed_roi, 1) if math.isfinite(n_needed_roi) else -1.0,
    }


def bankroll_performance(
    bets: Iterable[BetRecord],
    starting_bankroll: float = 1000.0,
) -> dict[str, float]:
    """Compute equity curve drawdown, Sharpe ratio, profit factor, streaks, and Brier score."""
    items = list(bets)
    if not items:
        raise ValueError("Need at least one bet.")
    if starting_bankroll <= 0:
        raise ValueError("starting_bankroll must be positive.")

    equity = starting_bankroll
    peak = starting_bankroll
    max_dd_pct = 0.0
    gross_win = 0.0
    gross_loss = 0.0
    returns: list[float] = []
    cur_win = cur_loss = max_win_streak = max_loss_streak = 0

    brier_acc = 0.0
    for b in items:
        pnl = (b.stake * (american_to_decimal(b.bet_odds) - 1.0)) if b.won else -b.stake
        returns.append(pnl / b.stake if b.stake > 0 else 0.0)
        equity += pnl
        peak = max(peak, equity)
        dd = (peak - equity) / peak if peak > 0 else 0.0
        max_dd_pct = max(max_dd_pct, dd)

        if pnl > 0:
            gross_win += pnl
            cur_win += 1
            cur_loss = 0
            max_win_streak = max(max_win_streak, cur_win)
        else:
            gross_loss += abs(pnl)
            cur_loss += 1
            cur_win = 0
            max_loss_streak = max(max_loss_streak, cur_loss)

        outcome = 1.0 if b.won else 0.0
        brier_acc += (b.model_prob - outcome) ** 2

    mean_ret = statistics.mean(returns)
    std_ret = statistics.stdev(returns) if len(returns) > 1 else 0.0
    sharpe = (mean_ret / std_ret) * math.sqrt(len(returns)) if std_ret > 0 else 0.0
    profit_factor = gross_win / gross_loss if gross_loss > 0 else float("inf")

    return {
        "starting_bankroll": round(starting_bankroll, 2),
        "ending_bankroll": round(equity, 2),
        "total_return_pct": round(((equity - starting_bankroll) / starting_bankroll) * 100.0, 2),
        "max_drawdown_pct": round(max_dd_pct * 100.0, 2),
        "sharpe_ratio": round(sharpe, 3),
        "profit_factor": round(profit_factor, 3) if math.isfinite(profit_factor) else 999.0,
        "max_win_streak": float(max_win_streak),
        "max_loss_streak": float(max_loss_streak),
        "model_brier_score": round(brier_acc / len(items), 5),
    }
