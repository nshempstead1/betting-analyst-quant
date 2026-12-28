#!/usr/bin/env python3
"""Build EXACT-TIMESTAMP-LOCKED 2025 & 2026 multi-book panels (ZERO intra-horizon lookahead!).

CRITICAL INTEGRITY GUARANTEE:
For every (event_id, horizon), we select ONE SINGLE exact `requested_time_utc` snapshot
within tight lead-time windows:
  - 24h: lead_time in [18h, 30h] (closest to 24h)
  - 6h : lead_time in [4h, 8h]   (closest to 6h)
  - 60m: lead_time in [30m, 90m] (closest to 60m)
  - 5m : lead_time in [1m, 20m]  (closest to 5m)
Every bookmaker (Pinnacle, DK, FD, BetMGM, Caesars, Kalshi, Polymarket US) on a row comes
from that EXACT SAME `requested_time_utc` timestamp, with `bookmaker_update_time_utc <= requested_time_utc < scheduled_start_utc`.
"""
from __future__ import annotations

import gc
import math
import os
import sys
from collections import defaultdict
from pathlib import Path

if os.environ.get("POLYMARKET_LIVE_TRADING") == "1":
    raise SystemExit("REFUSED: POLYMARKET_LIVE_TRADING=1")

sys.path.insert(0, "/opt/quant-lab-v2/odds_collector")
sys.path.insert(0, "/opt/quant-lab-v2/workspaces/antigravity/v7_vig_lab")
import numpy as np
import pandas as pd
import odds_2526_evaluate_3agent as ev
import build_v7_panel as b

REL_DIR = Path("/opt/quant-lab-v2/data/approved_price_exports/odds_api_v4_releases/odds_v4_2526_20261225T000451Z")
OUT_DIR = Path("/opt/quant-lab-v2/workspaces/antigravity/v7_vig_lab")
US_BOOKS = ["draftkings", "fanduel", "betmgm", "williamhill_us"]
CUTOFF_UTC = "2026-12-22T00:00:00Z"

# Exact tight horizon windows (seconds before scheduled_start_utc): (target_s, lo_s, hi_s)
HORIZON_SPECS = [
    ("24h", 24 * 3600, 18 * 3600, 30 * 3600),
    ("6h",   6 * 3600,  4 * 3600,  8 * 3600),
    ("60m",      3600, 30 * 60,   90 * 60),
    ("5m",    5 * 60,       60,   20 * 60),
]


def load_v6_all() -> dict[str, pd.DataFrame]:
    g_nhl = pd.read_csv("/opt/betting-analyst-quant/data/cache/nhl_games.csv")
    nh_date_map = dict(zip(g_nhl["game_id"].astype(str), g_nhl["game_date"].astype(str).str.slice(0, 10)))
    # Extra strictly pre-game NHL xG/PDO/Goalie features keyed by game_id
    nhl_extra_cols = [
        "game_id", "home_goalie_gsax_pre", "away_goalie_gsax_pre",
        "home_xg_share_5v5_ewma", "away_xg_share_5v5_ewma",
        "home_pdo_5v5_ewma", "away_pdo_5v5_ewma",
        "home_goals_above_xg_ewma", "away_goals_above_xg_ewma",
        "home_hdxg_share_5v5_ewma", "away_hdxg_share_5v5_ewma",
        "xg_ridge_net_diff", "xg5_ridge_net_diff",
    ]
    nhl_extra = g_nhl[[c for c in nhl_extra_cols if c in g_nhl.columns]].copy()
    nhl_extra["canon_gid"] = nhl_extra["game_id"].astype(str)
    nhl_extra = nhl_extra.drop(columns=["game_id"]).drop_duplicates("canon_gid")

    out = {}
    for sp in ("NFL", "NBA", "NHL", "NCAAB", "NCAAF"):
        p = Path(f"/opt/quant-lab-v2/workspaces/antigravity/rebuild_2526/v6_out/{sp.lower()}/v6_predictions_{sp.lower()}.parquet")
        df = pd.read_parquet(p)
        if sp == "NHL":
            def _canon(gid):
                s = str(gid)
                return f"{s.split('_')[0]}0{s.split('_')[1]}" if "_" in s else s
            df["canon_gid"] = [_canon(g) for g in df["game_id"]]
            df["game_date"] = [nh_date_map.get(c, str(fb)[:10]) for c, fb in zip(df["canon_gid"], df["game_date"])]
            df = df.merge(nhl_extra, on="canon_gid", how="left")
            df["home_team"] = df["home_team"].map(b._norm_nhl_name)
            df["away_team"] = df["away_team"].map(b._norm_nhl_name)
        else:
            df["game_date"] = df["game_date"].astype(str).str.slice(0, 10)
        df = df[df["game_date"] < "2026-12-22"].copy()
        df = b.add_rest_features(df)
        out[sp] = df
    return out


def power_devig_vec(dec_a: np.ndarray, dec_b: np.ndarray) -> np.ndarray:
    out = np.full(len(dec_a), np.nan, dtype=np.float64)
    valid = np.isfinite(dec_a) & np.isfinite(dec_b) & (dec_a > 1.005) & (dec_b > 1.005)
    if not valid.any():
        return out
    qa = np.clip(1.0 / dec_a[valid], 1e-6, 0.9999)
    qb = np.clip(1.0 / dec_b[valid], 1e-6, 0.9999)
    k = np.ones_like(qa)
    la, lb = np.log(qa), np.log(qb)
    pos = (qa + qb) > 1.0001
    if pos.any():
        kp = np.ones(pos.sum(), dtype=np.float64)
        qap, qbp, lap, lbp = qa[pos], qb[pos], la[pos], lb[pos]
        for _ in range(10):
            pa, pb = np.power(qap, kp), np.power(qbp, kp)
            df = pa * lap + pb * lbp
            kp = np.clip(kp - (pa + pb - 1.0) / np.where(np.abs(df) < 1e-12, -1e-12, df), 0.5, 5.0)
        k[pos] = kp
    pa_o, pb_o = np.power(qa, k), np.power(qb, k)
    out[valid] = pa_o / (pa_o + pb_o)
    return out


def build_exact_year(year: int, v6_map: dict[str, pd.DataFrame]) -> pd.DataFrame:
    q_path = REL_DIR / f"odds_v4_quotes_{year}.parquet"
    cols = [
        "sport", "event_id", "home_team", "away_team",
        "scheduled_start_utc", "requested_time_utc", "bookmaker_key",
        "bookmaker_update_time_utc", "market", "line",
        "side_a_decimal", "side_b_decimal", "is_pregame_valid",
    ]
    parts = []
    for sp in ("NFL", "NBA", "NHL", "NCAAB", "NCAAF"):
        q = pd.read_parquet(q_path, columns=cols, filters=[("sport", "==", sp)])
        if q.empty:
            continue
        q = q[
            (q["is_pregame_valid"] == True)
            & (q["scheduled_start_utc"] < CUTOFF_UTC)
            & (q["side_a_decimal"] > 1.01)
            & (q["side_b_decimal"] > 1.01)
        ].copy()
        upd = q["bookmaker_update_time_utc"].fillna("")
        req = q["requested_time_utc"].fillna("")
        q = q[(upd == "") | (upd <= req)].copy()
        if q.empty:
            continue

        # Exact lead_time in seconds
        t_start = pd.to_datetime(q["scheduled_start_utc"], utc=True)
        t_req = pd.to_datetime(q["requested_time_utc"], utc=True)
        lead_s = (t_start - t_req).dt.total_seconds().to_numpy(dtype=np.float64)
        q["lead_s"] = lead_s

        # Assign tight exact horizon bucket (rejecting months-old stale quotes!)
        hz_arr = np.full(len(q), "", dtype=object)
        dist_arr = np.full(len(q), 1e12, dtype=np.float64)
        for hname, target_s, lo_s, hi_s in HORIZON_SPECS:
            m = (lead_s >= lo_s) & (lead_s <= hi_s)
            hz_arr[m] = hname
            dist_arr[m] = np.abs(lead_s[m] - target_s)
        q["horizon"] = hz_arr
        q["hz_dist"] = dist_arr
        q = q[q["horizon"] != ""].copy()
        if q.empty:
            continue

        # CRITICAL ANTI-LEAKAGE LOCK:
        # Pick ONE SINGLE `requested_time_utc` per (event_id, horizon) — closest to target horizon!
        ev_snap = (
            q[["event_id", "horizon", "requested_time_utc", "hz_dist"]]
            .drop_duplicates()
            .sort_values(["event_id", "horizon", "hz_dist", "requested_time_utc"])
            .drop_duplicates(subset=["event_id", "horizon"], keep="first")
        )
        q = q.merge(ev_snap[["event_id", "horizon", "requested_time_utc"]], on=["event_id", "horizon", "requested_time_utc"], how="inner")

        q["mkt"] = q["market"].map({"h2h": "ML", "spreads": "SPREAD", "totals": "TOTAL"})
        q = q[q["mkt"].notna()].copy()
        q["line_key"] = np.where(q["mkt"] == "ML", -9999.0, q["line"].round(2).fillna(-9999.0))
        q["power_a"] = power_devig_vec(q["side_a_decimal"].to_numpy(float), q["side_b_decimal"].to_numpy(float))
        q["game_date"] = q["scheduled_start_utc"].str.slice(0, 10)
        q = q.drop_duplicates(subset=["event_id", "mkt", "horizon", "bookmaker_key", "line_key"], keep="last")

        # Per (event_id, mkt, horizon, bookmaker_key): select EACH BOOK's OWN main line (closest to 50/50) at this EXACT timestamp!
        q["_bal"] = (q["power_a"] - 0.5).abs().fillna(0.5)
        q_main = q.sort_values(["event_id", "mkt", "horizon", "bookmaker_key", "_bal"]).drop_duplicates(
            subset=["event_id", "mkt", "horizon", "bookmaker_key"], keep="first"
        )

        # Build ONE clean row per (event_id, mkt, horizon) containing:
        # - Pinnacle's exact line + dec_a/dec_b + power_a at exact `requested_time_utc`
        # - Each US book's exact line + dec_a/dec_b at exact SAME `requested_time_utc`
        # - Exact same-line best US book dec_a/dec_b (ONLY across US books sharing Pinnacle's exact line!)
        # - Exact half-point dislocation (ONLY when a US book's live line at the EXACT SAME SECOND differs from Pinnacle's live line!)
        keys = ["event_id", "mkt", "horizon"]
        meta = q_main.groupby(keys, as_index=False).agg(
            sport=("sport", "first"),
            home_team=("home_team", "first"),
            away_team=("away_team", "first"),
            scheduled_start_utc=("scheduled_start_utc", "first"),
            requested_time_utc=("requested_time_utc", "first"),
            game_date=("game_date", "first"),
            n_books=("bookmaker_key", "nunique"),
        )
        pin = q_main[q_main["bookmaker_key"] == "pinnacle"][keys + ["line_key", "side_a_decimal", "side_b_decimal", "power_a"]].rename(
            columns={"line_key": "pin_line", "side_a_decimal": "pin_dec_a", "side_b_decimal": "pin_dec_b", "power_a": "pin_power_a"}
        )
        # Pivot individual US books + Kalshi + Polymarket US at the EXACT SAME timestamp
        piv_parts = [meta.merge(pin, on=keys, how="left")]
        for bk, prefix in [
            ("draftkings", "dk"), ("fanduel", "fd"), ("betmgm", "mgm"),
            ("williamhill_us", "czr"), ("kalshi", "kal"), ("polymarket_us", "pm"),
        ]:
            sub_bk = q_main[q_main["bookmaker_key"] == bk][keys + ["line_key", "side_a_decimal", "side_b_decimal", "power_a"]].rename(
                columns={"line_key": f"{prefix}_line", "side_a_decimal": f"{prefix}_dec_a", "side_b_decimal": f"{prefix}_dec_b", "power_a": f"{prefix}_power_a"}
            )
            piv_parts[0] = piv_parts[0].merge(sub_bk, on=keys, how="left")
        panel = piv_parts[0]

        # Compute exact SAME-LINE US best/median decimal (only from US books whose live line == pin_line, or median US line if no Pinnacle)
        us_lines = np.column_stack([panel[f"{p}_line"].to_numpy(float) for p in ("dk", "fd", "mgm", "czr")])
        us_da = np.column_stack([panel[f"{p}_dec_a"].to_numpy(float) for p in ("dk", "fd", "mgm", "czr")])
        us_db = np.column_stack([panel[f"{p}_dec_b"].to_numpy(float) for p in ("dk", "fd", "mgm", "czr")])
        us_pw = np.column_stack([panel[f"{p}_power_a"].to_numpy(float) for p in ("dk", "fd", "mgm", "czr")])
        pin_ln = panel["pin_line"].to_numpy(float)
        # Modal/median US line when Pinnacle absent
        with np.errstate(all="ignore"):
            us_med_line = np.nanmedian(us_lines, axis=1)
        ref_line = np.where(np.isfinite(pin_ln), pin_ln, us_med_line)
        same_ln = np.isfinite(us_lines) & (np.abs(us_lines - ref_line[:, None]) < 1e-6)

        us_da_same = np.where(same_ln, us_da, np.nan)
        us_db_same = np.where(same_ln, us_db, np.nan)
        us_pw_same = np.where(same_ln, us_pw, np.nan)
        with np.errstate(all="ignore"):
            panel["ref_line"] = ref_line
            panel["us_same_n"] = np.sum(same_ln, axis=1)
            panel["us_best_dec_a"] = np.nanmax(us_da_same, axis=1)
            panel["us_best_dec_b"] = np.nanmax(us_db_same, axis=1)
            panel["us_med_dec_a"] = np.nanmedian(us_da_same, axis=1)
            panel["us_med_dec_b"] = np.nanmedian(us_db_same, axis=1)
            panel["us_med_power_a"] = np.nanmedian(us_pw_same, axis=1)
            panel["us_std_power_a"] = np.nanstd(us_pw_same, axis=1)
        panel["ref_power_a"] = panel["pin_power_a"].fillna(panel["us_med_power_a"])

        # STRICTLY CAUSAL steam across horizons for the EXACT SAME (event_id, mkt, ref_line)!
        ek = ["event_id", "mkt"]
        piv_ref = panel.pivot(index=ek, columns="horizon", values="ref_power_a")
        piv_ln = panel.pivot(index=ek, columns="horizon", values="ref_line")
        for h in ("24h", "6h", "60m", "5m"):
            if h not in piv_ref.columns: piv_ref[h] = np.nan
            if h not in piv_ln.columns: piv_ln[h] = np.nan
        piv = pd.DataFrame({
            "ref_24h": piv_ref["24h"], "ref_6h": piv_ref["6h"], "ref_60m": piv_ref["60m"],
            "ln_24h": piv_ln["24h"], "ln_6h": piv_ln["6h"], "ln_60m": piv_ln["60m"],
            "eval_close5m_ref_a": piv_ref["5m"], "eval_close5m_line": piv_ln["5m"],
        }).reset_index()
        panel = panel.merge(piv, on=ek, how="left")
        hz = panel["horizon"].to_numpy()
        # Probability steam (only when same line) + Line move (for SPREAD/TOTAL, pure line movement in points!)
        same_24 = np.abs(panel["ref_line"] - panel["ln_24h"]) < 1e-6
        same_6 = np.abs(panel["ref_line"] - panel["ln_6h"]) < 1e-6
        panel["steam_prob_24h"] = np.where(np.isin(hz, ["6h", "60m", "5m"]) & same_24, panel["ref_power_a"] - panel["ref_24h"], 0.0)
        panel["steam_prob_6h"] = np.where(np.isin(hz, ["60m", "5m"]) & same_6, panel["ref_power_a"] - panel["ref_6h"], 0.0)
        panel["line_move_24h"] = np.where(np.isin(hz, ["6h", "60m", "5m"]) & (panel["mkt"] != "ML"), panel["ref_line"] - panel["ln_24h"], 0.0)
        panel["line_move_6h"] = np.where(np.isin(hz, ["60m", "5m"]) & (panel["mkt"] != "ML"), panel["ref_line"] - panel["ln_6h"], 0.0)
        panel = panel.drop(columns=["ref_24h", "ref_6h", "ref_60m", "ln_24h", "ln_6h", "ln_60m"])

        # Match outcomes + V6 fundamental predictions + rest + NHL xG/PDO/Goalie
        v6_sp = v6_map[sp]
        v6_by_date = defaultdict(list)
        for r in v6_sp.to_dict("records"):
            v6_by_date[r["game_date"]].append(r)
        uniq_ev = panel[["event_id", "game_date", "home_team", "away_team"]].drop_duplicates("event_id")
        mrows = []
        for r in uniq_ev.itertuples(index=False):
            gd = pd.Timestamp(r.game_date)
            rh = b._norm_nhl_name(r.home_team) if sp == "NHL" else r.home_team
            ra = b._norm_nhl_name(r.away_team) if sp == "NHL" else r.away_team
            matched = None
            for d_off in (0, -1, 1):
                ds = (gd + pd.Timedelta(days=d_off)).strftime("%Y-%m-%d")
                for cand in v6_by_date.get(ds, ()):
                    if (cand["home_team"] == rh and cand["away_team"] == ra) or (ev.teams_match(cand["home_team"], rh, sp) and ev.teams_match(cand["away_team"], ra, sp)):
                        matched = cand
                        break
                if matched is not None:
                    break
            if matched is not None:
                row_d = {
                    "event_id": r.event_id,
                    "home_win": matched.get("home_win"),
                    "actual_margin": matched.get("margin"),
                    "actual_total": matched.get("total"),
                    "v6_fund_p_home": matched.get("v6_fund_p_home"),
                    "v6_fund_margin": matched.get("v6_fund_margin"),
                    "v6_fund_total": matched.get("v6_fund_total"),
                    "v6_enh_p_home": matched.get("v6_enh_p_home"),
                    "v6_enh_margin": matched.get("v6_enh_margin"),
                    "rest_diff": matched.get("rest_diff"),
                    "home_b2b": matched.get("home_b2b"),
                    "away_b2b": matched.get("away_b2b"),
                    "home_g4d": matched.get("home_g4d"),
                    "away_g4d": matched.get("away_g4d"),
                }
                for xc in (
                    "home_goalie_gsax_pre", "away_goalie_gsax_pre",
                    "home_xg_share_5v5_ewma", "away_xg_share_5v5_ewma",
                    "home_pdo_5v5_ewma", "away_pdo_5v5_ewma",
                    "home_goals_above_xg_ewma", "away_goals_above_xg_ewma",
                    "xg_ridge_net_diff",
                ):
                    row_d[xc] = matched.get(xc, np.nan)
                mrows.append(row_d)
        if not mrows:
            continue
        panel = panel.merge(pd.DataFrame(mrows), on="event_id", how="inner")

        # V6 probability on ref_line
        sig_m, sig_t = b.SPORT_SIGMA[sp]
        is_ml, is_sp, is_tot = panel["mkt"] == "ML", panel["mkt"] == "SPREAD", panel["mkt"] == "TOTAL"
        v6_p = np.full(len(panel), np.nan)
        v6_p[is_ml] = panel.loc[is_ml, "v6_fund_p_home"].to_numpy(float)
        if is_sp.any():
            v6_p[is_sp] = b.norm_cdf_vec((panel.loc[is_sp, "v6_fund_margin"].to_numpy(float) + panel.loc[is_sp, "ref_line"].to_numpy(float)) / sig_m)
        if is_tot.any():
            v6_p[is_tot] = b.norm_cdf_vec((panel.loc[is_tot, "v6_fund_total"].to_numpy(float) - panel.loc[is_tot, "ref_line"].to_numpy(float)) / sig_t)
        panel["v6_prob_a"] = np.clip(v6_p, 1e-4, 1.0 - 1e-4)

        v6_ep = np.full(len(panel), np.nan)
        if sp == "NCAAB":
            v6_ep[is_ml] = panel.loc[is_ml, "v6_enh_p_home"].to_numpy(float)
            if is_sp.any():
                v6_ep[is_sp] = b.norm_cdf_vec((panel.loc[is_sp, "v6_enh_margin"].to_numpy(float) + panel.loc[is_sp, "ref_line"].to_numpy(float)) / sig_m)
        panel["v6_enh_prob_a"] = np.clip(v6_ep, 1e-4, 1.0 - 1e-4)

        # Settlement outcome for ref_line
        hw = panel["home_win"].to_numpy(float)
        am = panel["actual_margin"].to_numpy(float)
        at = panel["actual_total"].to_numpy(float)
        lk = panel["ref_line"].to_numpy(float)
        y_a = np.full(len(panel), np.nan)
        y_a[is_ml] = np.where(hw[is_ml] == 1.0, 1.0, np.where(hw[is_ml] == 0.0, 0.0, np.nan))
        sd = am[is_sp] + lk[is_sp]
        y_a[is_sp] = np.where(np.abs(sd) < 1e-9, -1.0, np.where(sd > 0, 1.0, 0.0))
        td = at[is_tot] - lk[is_tot]
        y_a[is_tot] = np.where(np.abs(td) < 1e-9, -1.0, np.where(td > 0, 1.0, 0.0))
        panel["y_a"] = y_a
        panel = panel[panel["y_a"].notna()].copy()

        # Count REAL simultaneous half-point dislocations (same exact `requested_time_utc`!)
        dis_cnt = 0
        for pfx in ("dk", "fd", "mgm", "czr", "kal", "pm"):
            diff = (panel[f"{pfx}_line"] - panel["pin_line"]).abs()
            dis_cnt += int(((panel["mkt"] != "ML") & (diff >= 0.49) & (diff <= 2.51)).sum())
        print(f"  [EXACT {year}] {sp:5s}: rows={len(panel):6,} | events={panel['event_id'].nunique():5,} | pin={panel['pin_power_a'].notna().mean()*100:4.1f}% | pm={panel['pm_dec_a'].notna().mean()*100:4.1f}% | real_simult_disloc={dis_cnt:,}", flush=True)
        parts.append(panel)
        del q, q_main, panel
        gc.collect()

    full = pd.concat(parts, ignore_index=True)
    full["eval_year"] = year
    out_path = OUT_DIR / f"panel_exact_{year}.parquet"
    full.to_parquet(out_path, index=False)
    print(f"SAVED {out_path} ({len(full):,} rows, {out_path.stat().st_size/1e6:.1f} MB)", flush=True)
    return full


def main() -> int:
    v6_map = load_v6_all()
    for yr in (2025, 2026):
        build_exact_year(yr, v6_map)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
