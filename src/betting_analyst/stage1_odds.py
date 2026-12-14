"""Stage 1: Multi-Sport Odds, Multi-Method Vig Removal, +EV, Portfolio Kelly & SGP Validator."""

from __future__ import annotations

import argparse
from typing import Iterable, Sequence


def american_to_decimal(american_odds: int) -> float:
    """Convert American odds (e.g., -110, +150) to decimal odds."""
    if american_odds == 0 or -100 < american_odds < 100:
        raise ValueError("American odds must be <= -100 or >= +100.")
    if american_odds > 0:
        return 1.0 + (american_odds / 100.0)
    return 1.0 + (100.0 / abs(american_odds))


def decimal_to_american(decimal_odds: float) -> int:
    """Convert decimal odds (> 1.0) to rounded American odds."""
    if decimal_odds <= 1.0:
        raise ValueError("decimal_odds must be > 1.0.")
    if decimal_odds >= 2.0:
        return int(round((decimal_odds - 1.0) * 100.0))
    return int(round(-100.0 / (decimal_odds - 1.0)))


def prob_to_american(prob: float) -> int:
    """Convert a fair win probability in (0, 1) to fair no-vig American odds."""
    if not 0.0 < prob < 1.0:
        raise ValueError("prob must be strictly between 0 and 1.")
    return decimal_to_american(1.0 / prob)


def american_to_implied_prob(american_odds: int) -> float:
    """Convert American odds to raw implied probability (including vig)."""
    if american_odds == 0 or -100 < american_odds < 100:
        raise ValueError("American odds must be <= -100 or >= +100.")
    if american_odds > 0:
        return 100.0 / (american_odds + 100.0)
    abs_odds = abs(american_odds)
    return abs_odds / (abs_odds + 100.0)


def remove_vig(odds_a: int, odds_b: int) -> tuple[float, float, float]:
    """Strip sportsbook vig proportionally (multiplicative): (fair_prob_a, fair_prob_b, hold_pct)."""
    imp_a = american_to_implied_prob(odds_a)
    imp_b = american_to_implied_prob(odds_b)
    total_implied = imp_a + imp_b
    hold_pct = (total_implied - 1.0) * 100.0
    return imp_a / total_implied, imp_b / total_implied, hold_pct


def _power_devig_probs(raw_probs: Sequence[float]) -> list[float]:
    """Solve sum(p_i ** k) = 1 for k > 0 via bisection (handles favorite-longshot bias)."""
    total = sum(raw_probs)
    if abs(total - 1.0) < 1e-12:
        return list(raw_probs)
    # If total > 1, k > 1 shrinks probabilities (more on longshots). If total < 1 (arb), 0 < k < 1.
    lo, hi = (1.0, 2.0) if total > 1.0 else (1e-6, 1.0)
    if total > 1.0:
        while sum(p ** hi for p in raw_probs) > 1.0:
            hi *= 2.0
    else:
        while sum(p ** lo for p in raw_probs) < 1.0:
            lo *= 0.5
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        val = sum(p ** mid for p in raw_probs)
        if val > 1.0:
            lo = mid
        else:
            hi = mid
    k = 0.5 * (lo + hi)
    fair = [p ** k for p in raw_probs]
    norm = sum(fair)
    return [p / norm for p in fair]


def _shin_devig_probs(raw_probs: Sequence[float]) -> list[float]:
    """Shin (1991/1993) insider-trading devig via bisection on z in [0, 1)."""
    total = sum(raw_probs)
    if total <= 1.0 + 1e-12:
        return [p / total for p in raw_probs]

    def shin_probs(z: float) -> list[float]:
        denom = 2.0 * (1.0 - z)
        return [(((z * z + 4.0 * (1.0 - z) * (p * p) / total) ** 0.5) - z) / denom for p in raw_probs]

    lo, hi = 0.0, 1.0 - 1e-9
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if sum(shin_probs(mid)) > 1.0:
            lo = mid
        else:
            hi = mid
    fair = shin_probs(0.5 * (lo + hi))
    norm = sum(fair)
    return [p / norm for p in fair]


def remove_vig_multiway(
    odds_list: Sequence[int],
    method: str = "power",
) -> tuple[list[float], float]:
    """Devig a 2-way, 3-way (e.g. NHL 60-min), or N-way market.

    Supported methods: 'multiplicative', 'power', 'shin'.
    Returns (fair_probs, hold_pct).
    """
    if len(odds_list) < 2:
        raise ValueError("Need at least two outcomes to remove vig.")
    raw = [american_to_implied_prob(o) for o in odds_list]
    total = sum(raw)
    hold_pct = (total - 1.0) * 100.0

    m = method.strip().lower()
    if m == "multiplicative":
        fair = [p / total for p in raw]
    elif m == "power":
        fair = _power_devig_probs(raw)
    elif m == "shin":
        fair = _shin_devig_probs(raw)
    else:
        raise ValueError(f"Unknown devig method '{method}'. Use 'multiplicative', 'power', or 'shin'.")
    return fair, hold_pct


def remove_vig_power(odds_a: int, odds_b: int) -> tuple[float, float, float]:
    """Two-way Power method devig: (fair_prob_a, fair_prob_b, hold_pct)."""
    fair, hold = remove_vig_multiway([odds_a, odds_b], method="power")
    return fair[0], fair[1], hold


def remove_vig_shin(odds_a: int, odds_b: int) -> tuple[float, float, float]:
    """Two-way Shin method devig: (fair_prob_a, fair_prob_b, hold_pct)."""
    fair, hold = remove_vig_multiway([odds_a, odds_b], method="shin")
    return fair[0], fair[1], hold


def consensus_fair_prob(
    book_quotes: Sequence[tuple[int, int]],
    weights: Sequence[float] | None = None,
    method: str = "power",
) -> tuple[float, float, float]:
    """Compute weighted sharp-consensus fair probabilities across multiple sportsbooks.

    Each quote in book_quotes is (odds_side_a, odds_side_b).
    Returns (consensus_prob_a, consensus_prob_b, avg_hold_pct).
    """
    if not book_quotes:
        raise ValueError("At least one book quote is required.")
    if weights is None:
        w = [1.0] * len(book_quotes)
    else:
        if len(weights) != len(book_quotes) or any(x <= 0 for x in weights):
            raise ValueError("weights must match book_quotes length and be positive.")
        w = list(weights)

    w_sum = sum(w)
    prob_a_acc = 0.0
    hold_acc = 0.0
    for (oa, ob), weight in zip(book_quotes, w):
        fair, hold = remove_vig_multiway([oa, ob], method=method)
        prob_a_acc += fair[0] * (weight / w_sum)
        hold_acc += hold * (weight / w_sum)
    return prob_a_acc, 1.0 - prob_a_acc, hold_acc


def expected_value(model_prob: float, american_odds: int, stake: float = 100.0) -> float:
    """Calculate expected value ($ EV) for a wager."""
    if not 0.0 < model_prob < 1.0:
        raise ValueError("model_prob must be strictly between 0 and 1.")
    if stake <= 0:
        raise ValueError("stake must be positive.")
    dec_odds = american_to_decimal(american_odds)
    return (model_prob * stake * (dec_odds - 1.0)) - ((1.0 - model_prob) * stake)


def kelly_fraction(model_prob: float, american_odds: int, fraction: float = 0.25) -> float:
    """Calculate fractional Kelly bankroll stake percentage (0.0 if negative EV)."""
    if not 0.0 < model_prob < 1.0:
        raise ValueError("model_prob must be strictly between 0 and 1.")
    if not 0.0 < fraction <= 1.0:
        raise ValueError("fraction must be in (0, 1].")
    b = american_to_decimal(american_odds) - 1.0
    q = 1.0 - model_prob
    full_kelly = ((b * model_prob) - q) / b
    return max(0.0, full_kelly * fraction)


def edge_metrics(
    model_prob: float,
    american_odds: int,
    opp_odds: int | None = None,
    stake: float = 100.0,
    devig_method: str = "power",
    kelly_mult: float = 0.25,
) -> dict[str, float]:
    """Return a structured dictionary of pricing, edge, EV, and Kelly sizing metrics."""
    imp = american_to_implied_prob(american_odds)
    dec = american_to_decimal(american_odds)
    ev = expected_value(model_prob, american_odds, stake)
    ev_pct = (ev / stake) * 100.0
    k_frac = kelly_fraction(model_prob, american_odds, kelly_mult)

    result: dict[str, float] = {
        "implied_prob": round(imp, 6),
        "decimal_odds": round(dec, 6),
        "fair_american_model": float(prob_to_american(model_prob)),
        "ev_dollars": round(ev, 4),
        "ev_pct": round(ev_pct, 4),
        "kelly_fraction": round(k_frac, 6),
        "kelly_pct": round(k_frac * 100.0, 4),
    }
    if opp_odds is not None:
        fair, hold = remove_vig_multiway([american_odds, opp_odds], method=devig_method)
        result["market_fair_prob"] = round(fair[0], 6)
        result["opp_fair_prob"] = round(fair[1], 6)
        result["market_hold_pct"] = round(hold, 4)
        result["edge_vs_fair_pct"] = round((model_prob - fair[0]) * 100.0, 4)
    return result


def portfolio_kelly(
    opportunities: Sequence[dict[str, float]],
    kelly_mult: float = 0.25,
    max_bet_pct: float = 0.03,
    max_total_exposure: float = 0.15,
    correlation_discount: float = 0.0,
) -> list[float]:
    """Compute risk-capped simultaneous bankroll stakes for a slate of +EV opportunities.

    Each item in opportunities requires 'model_prob' and 'american_odds'.
    Optional 'corr_group_size' (>=1) discounts correlated bets on the same game.
    Returns bankroll fraction (0.0 to max_bet_pct) for each opportunity.
    """
    if not 0.0 < max_bet_pct <= 1.0:
        raise ValueError("max_bet_pct must be in (0, 1].")
    if not 0.0 < max_total_exposure <= 1.0:
        raise ValueError("max_total_exposure must be in (0, 1].")

    raw_stakes: list[float] = []
    for opp in opportunities:
        base = kelly_fraction(float(opp["model_prob"]), int(opp["american_odds"]), fraction=kelly_mult)
        group_size = max(1.0, float(opp.get("corr_group_size", 1.0)))
        if group_size > 1.0 and correlation_discount > 0.0:
            base /= 1.0 + correlation_discount * (group_size - 1.0)
        raw_stakes.append(min(base, max_bet_pct))

    total = sum(raw_stakes)
    if total > max_total_exposure and total > 0.0:
        scale = max_total_exposure / total
        raw_stakes = [s * scale for s in raw_stakes]
    return [round(s, 6) for s in raw_stakes]


CONFLICT_RULES: dict[str, list[tuple[str, str, str]]] = {
    "NFL": [
        (
            "heavy_favorite_blowout",
            "favorite_rb_under_volume",
            "Blowout script favors favorite run volume; pairing with under rushing volume conflicts.",
        ),
        (
            "run_control_blowout",
            "trailing_qb_downfield_over",
            "Run-control blowout limits total plays and deep-dropback volume.",
        ),
        (
            "heavy_wind_weather",
            "deep_pass_yards_over",
            "High wind/rain suppresses ADOT and deep passing efficiency.",
        ),
        (
            "underdog_ml_upset",
            "favorite_qb_passing_td_over",
            "Underdog upset script typically implies lower favorite scoring efficiency.",
        ),
        (
            "game_under_low_scoring",
            "both_qbs_passing_yards_over",
            "Low-scoring game script conflicts with elevated passing totals for both quarterbacks.",
        ),
    ],
    "NBA": [
        (
            "heavy_favorite_blowout",
            "starter_4q_over",
            "Wide blowout margin risks 4th-quarter starter benching.",
        ),
        (
            "slow_pace_grind",
            "game_total_over_alt",
            "Low-possession grind script directly opposes elevated alternate totals.",
        ),
        (
            "road_b2b_fatigue",
            "road_team_4q_ml",
            "Tired legs on road back-to-backs disproportionately hurt 4Q efficiency.",
        ),
        (
            "foul_trouble_big",
            "big_rebounds_over",
            "High foul-rate matchup reduces court time and rebounding ceilings.",
        ),
    ],
    "NHL": [
        (
            "heavy_favorite_blowout",
            "empty_net_desperation",
            "Non-competitive blowout reduces late empty-net pull probability.",
        ),
        (
            "backup_goalie_start",
            "game_under_5_5",
            "Weak backup goalie elevates expected goals against and conflicts with low totals.",
        ),
        (
            "low_event_trapping_game",
            "both_teams_high_sog_over",
            "Low-event defensive script limits shot-on-goal volume for both sides.",
        ),
        (
            "favorite_puckline_minus_1_5",
            "game_goes_to_ot",
            "Regulation-tie OT games cannot cash a -1.5 puck line.",
        ),
    ],
}


def validate_sgp_legs(sport: str, legs: Iterable[str]) -> list[str]:
    """Check SGP leg tags for common narrative conflicts."""
    sport_key = sport.strip().upper()
    leg_set = {leg.strip().lower() for leg in legs}
    warnings: list[str] = []
    for leg_a, leg_b, message in CONFLICT_RULES.get(sport_key, []):
        if leg_a in leg_set and leg_b in leg_set:
            warnings.append(f"[{sport_key} Conflict] {leg_a} + {leg_b}: {message}")
    return warnings


def format_odds_report(
    odds: int,
    model_prob: float,
    stake: float = 100.0,
    opp_odds: int | None = None,
    kelly_mult: float = 0.25,
    devig_method: str = "power",
) -> str:
    """Build a human-readable CLI summary for a bet, with optional no-vig analysis."""
    lines = [f"Implied: {american_to_implied_prob(odds):.2%}"]
    if opp_odds is not None:
        fair, hold_pct = remove_vig_multiway([odds, opp_odds], method=devig_method)
        fair_a, fair_b = fair[0], fair[1]
        edge_vs_fair = model_prob - fair_a
        lines.append(f"No-Vig Fair: {fair_a:.2%} (Opp: {fair_b:.2%}, Hold: {hold_pct:.2f}%)")
        lines.append(f"Edge vs Fair: {edge_vs_fair:+.2%}")
    lines.append(f"EV (${stake:.0f}): ${expected_value(model_prob, odds, stake):+.2f}")
    lines.append(f"{kelly_mult:.2f}x Kelly: {kelly_fraction(model_prob, odds, kelly_mult) * 100:.2f}%")
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Multi-Sport Odds & +EV Calculator")
    parser.add_argument("--odds", type=int, required=True)
    parser.add_argument("--opp-odds", type=int, default=None)
    parser.add_argument("--model-prob", type=float, required=True)
    parser.add_argument("--stake", type=float, default=100.0)
    parser.add_argument("--devig", choices=["multiplicative", "power", "shin"], default="power")
    args = parser.parse_args()
    print(format_odds_report(args.odds, args.model_prob, args.stake, args.opp_odds, devig_method=args.devig))
