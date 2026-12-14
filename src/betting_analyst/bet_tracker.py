"""Daily Bet Tracker, No-Vig CLV Audit & Correlated SGP Pricing CLI."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path

from betting_analyst.stage1_odds import expected_value, kelly_fraction, prob_to_american
from betting_analyst.stage2_clv import (
    BetRecord,
    append_bet_record,
    bankroll_performance,
    clv_significance_report,
    load_bets_csv,
    summarize_bets,
)
from betting_analyst.stage5_sim import simulate_correlated_sgp


def format_clv_dashboard(csv_path: str | Path, starting_bankroll: float = 1000.0) -> str:
    """Build a crisp CLI performance, CLV significance, and bankroll risk dashboard."""
    bets = load_bets_csv(csv_path)
    if not bets:
        return f"No bets found in {csv_path}."

    summary = summarize_bets(bets)
    perf = bankroll_performance(bets, starting_bankroll=starting_bankroll)

    lines = [
        f"\nBET LOG & CLV AUDIT ({Path(csv_path).name})",
        "=" * 84,
        f"{'BUCKET':<8} {'BETS':>5} {'STAKED':>10} {'PROFIT':>10} {'ROI%':>8} {'WIN%':>7} {'CLV%':>7} {'EXP_CLV_ROI':>12}",
        "-" * 84,
    ]
    for bucket, s in summary.items():
        lines.append(
            f"{bucket:<8} {int(s['bets']):>5d} ${s['staked']:>9.2f} ${s['net_profit']:>+9.2f} "
            f"{s['roi_pct']:>+7.2f}% {s['win_rate_pct']:>6.1f}% {s['avg_clv_pct']:>+6.2f}% {s['expected_clv_roi_pct']:>+11.2f}%"
        )

    lines.append("-" * 84)
    lines.append(
        f"Bankroll: ${perf['starting_bankroll']:.2f} -> ${perf['ending_bankroll']:.2f} "
        f"({perf['total_return_pct']:+.2f}%) | Max DD: {perf['max_drawdown_pct']:.2f}% | "
        f"Sharpe: {perf['sharpe_ratio']:.2f} | Profit Factor: {perf['profit_factor']:.2f} | "
        f"Model Brier: {perf['model_brier_score']:.4f}"
    )

    if len(bets) >= 2:
        sig = clv_significance_report(bets)
        sig_flag = "SIGNIFICANT (p < 0.05)" if sig["clv_p_value"] < 0.05 else "Need more sample"
        lines.append(
            f"CLV Significance: Mean CLV = {sig['mean_clv_pct']:+.2f}% | t = {sig['clv_t_stat']:.2f} | "
            f"p = {sig['clv_p_value']:.4f} [{sig_flag}]"
        )
    return "\n".join(lines)


def format_sgp_report(
    sport: str,
    probs: list[float],
    corr: float,
    book_odds: int,
    tags: list[str],
    stake: float = 100.0,
    n_sims: int = 25_000,
) -> str:
    """Simulate an equi-correlated multi-leg SGP via Gaussian Copula and evaluate +EV."""
    n = len(probs)
    mat = [[1.0 if i == j else corr for j in range(n)] for i in range(n)]
    sim = simulate_correlated_sgp(sport, probs, mat, leg_tags=tags, n_sims=n_sims)
    corr_p = float(sim["correlated_prob"])
    indep_p = float(sim["independent_prob"])
    fair_odds = prob_to_american(max(0.001, min(0.999, corr_p)))
    ev = expected_value(max(0.001, min(0.999, corr_p)), book_odds, stake)
    kelly = kelly_fraction(max(0.001, min(0.999, corr_p)), book_odds, fraction=0.25) * 100.0

    lines = [
        f"\nCORRELATED SGP SIMULATOR ({sport.upper()}, {n} legs, pairwise corr={corr:+.2f}, {n_sims:,} sims)",
        "-" * 78,
        f"Independent Hit Prob : {indep_p*100:.2f}% (Naive fair: {prob_to_american(max(0.001, min(0.999, indep_p))):+d})",
        f"Correlated Hit Prob  : {corr_p*100:.2f}% (True fair : {fair_odds:+d} | Lift: {sim['correlation_multiplier']:.2f}x)",
        f"Sportsbook Price     : {book_odds:+d}",
        f"Expected Value (${stake:.0f}) : ${ev:+.2f} ({(ev / stake) * 100:+.2f}% EV) | 0.25x Kelly: {kelly:.2f}%",
    ]
    warnings = sim["conflict_warnings"]
    if warnings:
        lines.append("SGP SCRIPT CONFLICT WARNINGS:")
        for w in warnings:
            lines.append(f"  [!] {w}")
    else:
        lines.append("Script Conflict Check: OK (no conflicting narrative tags detected)")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Daily Bet Tracker, CLV Auditor & Correlated SGP Pricer")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_sum = sub.add_parser("summary", help="Print ROI, CLV significance, and bankroll risk dashboard.")
    p_sum.add_argument("--csv", type=str, default="data/sample_bets.csv")
    p_sum.add_argument("--bankroll", type=float, default=1000.0)

    p_log = sub.add_parser("log", help="Append a graded wager to your CSV bet log.")
    p_log.add_argument("--csv", type=str, default="data/my_bets.csv")
    p_log.add_argument("--sport", choices=["NFL", "NBA", "NHL"], required=True)
    p_log.add_argument("--market", type=str, required=True)
    p_log.add_argument("--bet-odds", type=int, required=True)
    p_log.add_argument("--closing-odds", type=int, required=True)
    p_log.add_argument("--closing-opp-odds", type=int, default=None)
    p_log.add_argument("--stake", type=float, required=True)
    p_log.add_argument("--won", type=str, required=True, choices=["true", "false", "1", "0", "yes", "no"])
    p_log.add_argument("--model-prob", type=float, required=True)
    p_log.add_argument("--game-id", type=str, default="")

    p_sgp = sub.add_parser("sgp", help="Price a correlated multi-leg SGP with conflict guardrails.")
    p_sgp.add_argument("--sport", choices=["NFL", "NBA", "NHL"], required=True)
    p_sgp.add_argument("--probs", nargs="+", type=float, required=True, help="Individual leg fair probabilities.")
    p_sgp.add_argument("--corr", type=float, default=0.35, help="Pairwise leg correlation (-0.9 to 0.9).")
    p_sgp.add_argument("--odds", type=int, required=True, help="Sportsbook SGP American odds (e.g. 260).")
    p_sgp.add_argument("--tags", nargs="*", default=[], help="Optional SGP script tags for conflict checking.")
    p_sgp.add_argument("--stake", type=float, default=100.0)
    p_sgp.add_argument("--sims", type=int, default=25_000)

    args = parser.parse_args(argv)
    if args.cmd == "summary":
        print(format_clv_dashboard(args.csv, starting_bankroll=args.bankroll))
    elif args.cmd == "log":
        rec = BetRecord(
            sport=args.sport,
            market=args.market,
            bet_odds=args.bet_odds,
            closing_odds=args.closing_odds,
            closing_opp_odds=args.closing_opp_odds,
            stake=args.stake,
            won=args.won.lower() in {"true", "1", "yes"},
            model_prob=args.model_prob,
            game_id=args.game_id,
            placed_at=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        )
        append_bet_record(args.csv, rec)
        print(f"Logged {rec.sport} {rec.market} ({rec.bet_odds:+d} vs close {rec.closing_odds:+d}) to {args.csv}")
        print(format_clv_dashboard(args.csv))
    elif args.cmd == "sgp":
        print(format_sgp_report(args.sport, args.probs, args.corr, args.odds, args.tags, args.stake, args.sims))


if __name__ == "__main__":
    main()
