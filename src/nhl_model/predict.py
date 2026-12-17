"""Daily Live NHL Slate Predictor (Spreads / Puck Lines & Over/Unders Only + Confirmed Goalies + Kalshi/Novig)."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from nhl_model.config import (
    ARTIFACTS_DIR,
    CURRENT_SEASON,
    DEFAULT_FALLBACK_EXCH_EV_PCT,
    DEFAULT_MAX_EXCH_EV_PCT,
    DEFAULT_MIN_BOOK_EV_PCT,
    DEFAULT_MIN_EV_SPREAD,
    DEFAULT_MIN_EV_TOTAL,
    DEFAULT_MIN_EXCH_EV_PCT,
    DEFAULT_MIN_ORIG_PROB_EDGE_PCT,
    DEFAULT_MIN_PROB_EDGE_PCT,
    DEFAULT_SEASONS,
    ODDS_SEASONS,
    team_full_name,
)
from nhl_model.data.odds_loader import fetch_dailyfaceoff_goalies, fetch_live_espn_nhl_slate
from nhl_model.execution.kalshi import fetch_kalshi_nhl_markets, match_kalshi_markets_to_game
from nhl_model.execution.novig_sharp import fetch_novig_nhl_markets, match_novig_markets_to_game
from nhl_model.features.dataset import NHLFeatureBundle, build_live_game_feature_row, build_modeling_dataset
from nhl_model.models.pricing import (
    ev_at_american_odds,
    fractional_kelly,
    prob_to_american,
)
from nhl_model.models.spreads_totals import NHLSpreadsTotalsModel

ET_TZ = ZoneInfo("America/New_York")


def _fmt_odds(o: float | int | None) -> str:
    if o is None or (isinstance(o, float) and np.isnan(o)):
        return "—"
    iv = int(round(float(o)))
    return f"+{iv}" if iv > 0 else str(iv)


def _elevator_pitch_spread(
    *,
    pick_team: str,
    opp_team: str,
    pick_line: float,
    pick_is_home: bool,
    feats: dict[str, Any],
    goalie_info: dict[str, Any],
    fair_prob: float,
    best_ev_pct: float,
    exp_margin: float,
    p_ot: float,
    game_idx: int = 0,
) -> str:
    """Build a crisp, non-repetitive 1-2 sentence hockey elevator pitch explaining the puck-line lean."""
    drivers: list[str] = []

    # 1. Goalie GSAx / Backup angle
    h_gsax = float(feats.get("h_g_gsax60") or 0.0)
    a_gsax = float(feats.get("a_g_gsax60") or 0.0)
    pick_gsax = h_gsax if pick_is_home else a_gsax
    opp_gsax = a_gsax if pick_is_home else h_gsax
    opp_backup = bool((feats.get("a_is_backup") if pick_is_home else feats.get("h_is_backup")) or 0)
    opp_g_name = str((goalie_info.get("away_goalie_name") if pick_is_home else goalie_info.get("home_goalie_name")) or "")
    pick_g_name = str((goalie_info.get("home_goalie_name") if pick_is_home else goalie_info.get("away_goalie_name")) or "")

    if opp_backup and opp_g_name:
        drivers.append(f"{opp_team} is turning to backup {opp_g_name} in net")
    elif (pick_gsax - opp_gsax) >= 0.25 and pick_g_name:
        drivers.append(f"{pick_g_name} brings a +{pick_gsax - opp_gsax:.2f} GSAx/60 edge in goal")
    elif (opp_gsax - pick_gsax) >= 0.25 and pick_line > 0:
        drivers.append(f"even against strong goaltending, {pick_team} +{pick_line:g} cashes in any one-goal or OT finish ({p_ot*100:.0f}% OT prob)")

    # 2. Schedule / Fatigue / Altitude
    opp_b2b = bool((feats.get("a_is_b2b") if pick_is_home else feats.get("h_is_b2b")) or 0)
    opp_road_b2b = bool(pick_is_home and (feats.get("a_is_road_b2b") or 0))
    high_alt_b2b = bool(pick_is_home and (feats.get("high_alt_vis_b2b") or 0))
    rest_adv = float(feats.get("rest_diff") or 0.0) * (1.0 if pick_is_home else -1.0)
    if high_alt_b2b:
        drivers.append(f"{opp_team} skates into altitude on zero rest")
    elif opp_road_b2b:
        drivers.append(f"{opp_team} is on the tail end of a road back-to-back")
    elif opp_b2b:
        drivers.append(f"{opp_team} plays on a back-to-back")
    elif rest_adv >= 2.0:
        drivers.append(f"{pick_team} holds a +{int(rest_adv)}-day rest advantage")

    # 3. 5v5 xG & Special Teams
    xg_edge = float(feats.get("xg_5v5_diff") or 0.0) * (1.0 if pick_is_home else -1.0)
    hd_edge = float(feats.get("hd_xg_diff") or 0.0) * (1.0 if pick_is_home else -1.0)
    st_edge = float(feats.get("st_diff") or 0.0) * (1.0 if pick_is_home else -1.0)
    if abs(xg_edge) >= 0.30 and xg_edge > 0:
        drivers.append(f"{pick_team} owns a +{xg_edge:.2f} 5v5 xG/game edge")
    elif hd_edge >= 0.25:
        drivers.append(f"{pick_team} controls high-danger chances (+{hd_edge:.2f} HD xG)")
    if st_edge >= 0.20:
        drivers.append("special teams tilt heavily their way")

    # 4. Hockey puck-line physics (OT protection for +1.5 vs Empty-Net upside for -1.5)
    if pick_line > 0:
        physics = f"With {p_ot*100:.0f}% projected OT probability, {pick_team} +{pick_line:g} gets automatic overtime/shootout protection ({fair_prob*100:.1f}% fair cover)."
    else:
        physics = f"Our regulation + empty-net goal model projects a {abs(exp_margin):.2f}-goal edge for {pick_team}, giving {pick_team} {pick_line:g} a {fair_prob*100:.1f}% cover probability."

    if drivers:
        lead = drivers[0][0].upper() + drivers[0][1:]
        extra = f" and {drivers[1]}" if len(drivers) > 1 else ""
        return f"{lead}{extra}. {physics}"
    return physics


def _elevator_pitch_total(
    *,
    direction: str,
    total_line: float,
    away_team: str,
    home_team: str,
    feats: dict[str, Any],
    goalie_info: dict[str, Any],
    exp_total: float,
    fair_prob: float,
    p_push: float,
) -> str:
    """Build a crisp 1-2 sentence hockey elevator pitch explaining the Over/Under lean."""
    drivers: list[str] = []
    g_sum = float(feats.get("goalie_gsax_sum") or 0.0)
    backups = int(round(float(feats.get("backup_sum") or 0.0)))
    st_sum = float(feats.get("st_sum") or 1.24)
    xg_sum = float(feats.get("xg_sum_10") or 4.70)
    h_g = str(goalie_info.get("home_goalie_name") or "")
    a_g = str(goalie_info.get("away_goalie_name") or "")

    if direction == "OVER":
        if backups >= 1:
            drivers.append(f"backup goaltending ({backups} backup starter{'s' if backups > 1 else ''}) lowers the save-percentage floor")
        elif g_sum <= -0.30:
            drivers.append(f"both projected netminders combine for {g_sum:+.2f} GSAx/60")
        if xg_sum >= 5.15:
            drivers.append(f"recent 5v5 pace between {away_team} and {home_team} projects {xg_sum:.2f} even-strength xG")
        if st_sum >= 1.42:
            drivers.append("high penalty/power-play volume pushes special-teams scoring up")
    else:
        if g_sum >= 0.30:
            g_lbl = f"{a_g} vs {h_g}" if (a_g and h_g) else "both goalies"
            drivers.append(f"{g_lbl} bring a combined +{g_sum:.2f} GSAx/60 crease advantage")
        if xg_sum <= 4.35:
            drivers.append(f"tight 5v5 defensive structures suppress pace to {xg_sum:.2f} xG")
        if bool(feats.get("h_is_b2b")) or bool(feats.get("a_is_b2b")):
            drivers.append("back-to-back legs tend to slow transition tempo")

    push_note = f" ({p_push*100:.0f}% push)" if p_push >= 0.03 else ""
    summary = f"Our regulation + OT/empty-net simulator projects {exp_total:.2f} total goals vs. {total_line:g} ({fair_prob*100:.1f}% fair {direction}{push_note})."
    if drivers:
        lead = drivers[0][0].upper() + drivers[0][1:]
        extra = f" while {drivers[1]}" if len(drivers) > 1 else ""
        return f"{lead}{extra}. {summary}"
    return summary


def _classify_nhl_tier(
    *,
    best_ev_pct: float,
    book_ev_pct: float | None,
    orig_agrees: bool,
    prob_edge_pct: float | None,
    orig_prob_edge_pct: float | None,
    min_gp: float,
    goalies_confirmed: bool,
    guardrail_reason: str = "",
) -> tuple[str, str]:
    """Assign disciplined confidence tier (`STRONG`, `PLAY`, `WAIT_GOALIE`, `LEAN`, `PASS`).

    Operationalized from 4-season (2024-2027) walk-forward validation:
      - Must clear >= +3.0% EV vs vigged consensus sportsbook line (`book_ev_pct >= 3.0%`)
        AND originating hockey-physics model must beat book vig (`orig_agrees == True`)
        AND live exchange quote must be in `[5.0%, 20.0%]` with `prob_edge >= 2.5%`.
      - When matching sportsbook odds are unavailable, require the mathematical equivalent:
        `best_ev_pct in [6.0%, 20.0%]`, `prob_edge >= 2.5%`, `orig_prob_edge >= 2.0%`.
    """
    if min_gp < 5.0:
        return "PASS", "Early-season sample (<5 GP)"
    if guardrail_reason:
        return "LEAN" if best_ev_pct >= 2.0 else "PASS", guardrail_reason
    if best_ev_pct > DEFAULT_MAX_EXCH_EV_PCT:
        return "PASS", f"+{best_ev_pct:.1f}% EV exceeds {DEFAULT_MAX_EXCH_EV_PCT:.0f}% sanity cap (possible stale quote)"

    prob_ok = (prob_edge_pct is None) or (prob_edge_pct >= DEFAULT_MIN_PROB_EDGE_PCT)
    if book_ev_pct is not None:
        qualifies_ev = (
            book_ev_pct >= DEFAULT_MIN_BOOK_EV_PCT
            and best_ev_pct >= DEFAULT_MIN_EXCH_EV_PCT
            and orig_agrees
            and prob_ok
        )
    else:
        orig_pe_ok = (orig_prob_edge_pct is None and orig_agrees) or (
            orig_prob_edge_pct is not None and orig_prob_edge_pct >= DEFAULT_MIN_ORIG_PROB_EDGE_PCT
        )
        qualifies_ev = (
            best_ev_pct >= DEFAULT_FALLBACK_EXCH_EV_PCT
            and prob_ok
            and orig_pe_ok
        )

    if qualifies_ev:
        if not goalies_confirmed:
            return "WAIT_GOALIE", f"+{best_ev_pct:.1f}% Exch EV (Book {book_ev_pct:+.1f}%) · Waiting for both goalies" if book_ev_pct is not None else f"+{best_ev_pct:.1f}% Exch EV · Waiting for both goalies"
        if (book_ev_pct is not None and book_ev_pct >= 4.0) or best_ev_pct >= 7.5:
            return "STRONG", f"+{best_ev_pct:.1f}% Exch EV · Vig-cleared + Confirmed goalies + Originating aligned"
        return "PLAY", f"+{best_ev_pct:.1f}% Exch EV · Vig-cleared BookEV >= 3% + Confirmed goalies"

    if best_ev_pct >= 2.0:
        if not prob_ok and prob_edge_pct is not None:
            return "LEAN", f"+{best_ev_pct:.1f}% EV · Prob edge {prob_edge_pct:.1f}% < {DEFAULT_MIN_PROB_EDGE_PCT:.1f}% floor"
        if book_ev_pct is not None and book_ev_pct < DEFAULT_MIN_BOOK_EV_PCT:
            return "LEAN", f"+{best_ev_pct:.1f}% Exch EV · Book EV {book_ev_pct:+.1f}% < +{DEFAULT_MIN_BOOK_EV_PCT:.0f}% vig-cleared gate"
        return "LEAN", f"+{best_ev_pct:.1f}% EV · Below vig-cleared bet threshold"
    return "PASS", f"{best_ev_pct:+.1f}% EV · Below edge threshold"


def build_live_nhl_slate(
    *,
    date_str: str | None = None,
    refresh_current: bool = True,
    bundle: NHLFeatureBundle | None = None,
    model: NHLSpreadsTotalsModel | None = None,
    fetch_exchanges: bool = True,
) -> dict[str, Any]:
    """Train/load production NHL spreads & totals model and score today's live slate."""
    target_date = date_str or datetime.now(ET_TZ).strftime("%Y-%m-%d")

    if bundle is None:
        bundle = build_modeling_dataset(
            seasons=DEFAULT_SEASONS,
            odds_seasons=ODDS_SEASONS,
            refresh_current=refresh_current,
        )

    # Strictly train on games BEFORE target_date (anti-leakage!)
    train_df = bundle.df[bundle.df["game_date_str"] < target_date].copy()
    if model is None:
        model = NHLSpreadsTotalsModel(use_opening_market=False).fit(train_df)

    live_games = fetch_live_espn_nhl_slate(target_date)
    dfo_goalies = fetch_dailyfaceoff_goalies()
    kalshi_mkts = fetch_kalshi_nhl_markets() if fetch_exchanges else {"spread": [], "total": []}
    novig_mkts = fetch_novig_nhl_markets() if fetch_exchanges else {"spread": [], "total": []}

    # Load latest backtest summary metrics for dashboard transparency
    bt_path = ARTIFACTS_DIR / "backtest_summary.json"
    bt_summary: dict[str, Any] = {}
    if bt_path.exists():
        try:
            bt_summary = json.loads(bt_path.read_text(encoding="utf-8"))
        except Exception:
            bt_summary = {}

    games_out: list[dict[str, Any]] = []
    n_kalshi = 0
    n_novig = 0
    n_confirmed_goalies = 0

    for idx, g in enumerate(live_games):
        away = g["away_team"]
        home = g["home_team"]
        g_info = dfo_goalies.get((away, home)) or {
            "home_goalie_name": "",
            "away_goalie_name": "",
            "home_goalie_status": "Unconfirmed",
            "away_goalie_status": "Unconfirmed",
            "home_goalie_confirmed": False,
            "away_goalie_confirmed": False,
            "both_goalies_confirmed": False,
        }
        if g_info.get("both_goalies_confirmed"):
            n_confirmed_goalies += 1

        home_sp = g.get("home_spread")
        if home_sp is None:
            home_sp = -1.5
        tot_line = g.get("total_line")
        if tot_line is None:
            tot_line = 6.0

        feat_row = build_live_game_feature_row(
            bundle.engine,
            season=CURRENT_SEASON,
            game_date_str=target_date,
            home_team=home,
            away_team=away,
            home_goalie_name=str(g_info.get("home_goalie_name") or ""),
            away_goalie_name=str(g_info.get("away_goalie_name") or ""),
            home_spread=home_sp,
            home_spread_odds=g.get("home_spread_odds"),
            away_spread_odds=g.get("away_spread_odds"),
            total_line=tot_line,
            over_odds=g.get("over_odds"),
            under_odds=g.get("under_odds"),
            home_ml=g.get("home_ml"),
            away_ml=g.get("away_ml"),
        )
        pred_df = model.predict(pd.DataFrame([feat_row]), use_open=False)
        pr = pred_df.iloc[0].to_dict()

        lam_h = float(pr["lam_home_reg"])
        lam_a = float(pr["lam_away_reg"])
        p_hc_anc = float(pr["p_home_cover"])
        p_ac_anc = float(pr["p_away_cover"])
        p_hc_ori = float(pr["orig_p_home_cover"])
        p_ov_anc = float(pr["p_over"])
        p_un_anc = float(pr["p_under"])
        p_ov_cond = float(pr["p_over_cond"])
        p_ov_ori = float(pr["orig_p_over"])
        p_push_tot = float(pr["p_total_push"])
        exp_total = float(pr["orig_exp_total"])
        exp_margin = float(pr["orig_exp_margin"])
        p_ot = float(pr["orig_p_ot"])

        # Log-odds calibration shift from originating to anchored (prevents phantom tail EV on longshots!)
        def _lgt(pv: float) -> float:
            pc = min(max(float(pv), 0.02), 0.98)
            return float(np.log(pc / (1.0 - pc)))

        sp_logit_delta = _lgt(p_hc_anc) - _lgt(p_hc_ori)
        non_push = max(0.70, 1.0 - p_push_tot)
        ov_logit_delta = _lgt(p_ov_cond) - _lgt(p_ov_ori / non_push)

        k_match = match_kalshi_markets_to_game(
            g,
            kalshi_mkts,
            lam_home_reg=lam_h,
            lam_away_reg=lam_a,
            en_prob_1goal=model.en_prob_1goal,
            anchored_spread_logit_delta=sp_logit_delta,
            anchored_over_logit_delta=ov_logit_delta,
        )
        nv_match = match_novig_markets_to_game(
            g,
            novig_mkts,
            lam_home_reg=lam_h,
            lam_away_reg=lam_a,
            en_prob_1goal=model.en_prob_1goal,
            anchored_spread_logit_delta=sp_logit_delta,
            anchored_over_logit_delta=ov_logit_delta,
        )
        if k_match["spread_quotes"] or k_match["total_quotes"]:
            n_kalshi += 1
        if nv_match["spread_quotes"] or nv_match["total_quotes"]:
            n_novig += 1

        # Evaluate Sportsbook main Puck Line
        h_sp_odds = g.get("home_spread_odds")
        a_sp_odds = g.get("away_spread_odds")
        ev_h_sp = ev_at_american_odds(p_hc_anc, h_sp_odds) * 100.0 if h_sp_odds is not None else -99.0
        ev_a_sp = ev_at_american_odds(p_ac_anc, a_sp_odds) * 100.0 if a_sp_odds is not None else -99.0
        pick_home_sp = ev_h_sp >= ev_a_sp
        sp_book_ev = ev_h_sp if pick_home_sp else ev_a_sp
        sp_team = home if pick_home_sp else away
        sp_opp = away if pick_home_sp else home
        sp_line = float(home_sp) if pick_home_sp else -float(home_sp)
        sp_prob = p_hc_anc if pick_home_sp else p_ac_anc
        sp_odds = h_sp_odds if pick_home_sp else a_sp_odds
        sp_orig_p = p_hc_ori if pick_home_sp else (1.0 - p_hc_ori)
        sp_orig_book_ev = ev_at_american_odds(sp_orig_p, sp_odds) * 100.0 if sp_odds is not None else -99.0
        sp_orig_agrees = (sp_orig_book_ev > 0.0) if sp_odds is not None else (sp_orig_p > 0.5)

        # Best exchange quote on main spread (-1.5/+1.5)
        all_sp_exch = [q for q in (k_match["spread_quotes"] + nv_match["spread_quotes"]) if q.get("is_main_line")]
        best_sp_exch = max(all_sp_exch, key=lambda x: x["ev_pct"]) if all_sp_exch else None
        best_sp_ev = max(sp_book_ev, float(best_sp_exch["ev_pct"]) if best_sp_exch else -99.0)
        sp_prob_edge_pct = (sp_prob - float(best_sp_exch["ask_price"])) * 100.0 if best_sp_exch else None
        sp_orig_prob_edge_pct = (sp_orig_p - float(best_sp_exch["ask_price"])) * 100.0 if best_sp_exch else None
        sp_book_ev_matched: float | None = sp_book_ev if sp_book_ev > -50 else None
        sp_orig_book_ev_matched: float | None = sp_orig_book_ev if sp_orig_book_ev > -50 else None
        if best_sp_exch and float(best_sp_exch["ev_pct"]) > sp_book_ev:
            sp_team = str(best_sp_exch["team"])
            sp_opp = away if sp_team == home else home
            sp_line = float(best_sp_exch["line"])
            pick_home_sp = sp_team == home
            sp_prob = float(best_sp_exch["model_prob"])
            sp_odds = best_sp_exch["american_odds"]
            sp_orig_p = p_hc_ori if pick_home_sp else (1.0 - p_hc_ori)
            sp_prob_edge_pct = (sp_prob - float(best_sp_exch["ask_price"])) * 100.0
            sp_orig_prob_edge_pct = (sp_orig_p - float(best_sp_exch["ask_price"])) * 100.0
            side_bk_odds = h_sp_odds if pick_home_sp else a_sp_odds
            if side_bk_odds is not None and abs((sp_line if pick_home_sp else -sp_line) - float(home_sp)) < 0.01:
                sp_book_ev_matched = ev_at_american_odds(p_hc_anc if pick_home_sp else p_ac_anc, side_bk_odds) * 100.0
                sp_orig_book_ev_matched = ev_at_american_odds(sp_orig_p, side_bk_odds) * 100.0
                sp_orig_agrees = sp_orig_book_ev_matched > 0.0
            else:
                sp_book_ev_matched = None
                sp_orig_book_ev_matched = None
                sp_orig_agrees = (sp_orig_prob_edge_pct or 0.0) >= DEFAULT_MIN_ORIG_PROB_EDGE_PCT

        sp_guard = (
            "Road Fav -1.5 guardrail (29.2% / -25.3% OOF ROI across 2024-2027)"
            if (not pick_home_sp and sp_line < 0)
            else ""
        )
        sp_tier, sp_tier_reason = _classify_nhl_tier(
            best_ev_pct=best_sp_ev if best_sp_ev > -50 else 0.0,
            book_ev_pct=sp_book_ev_matched,
            orig_agrees=sp_orig_agrees,
            prob_edge_pct=sp_prob_edge_pct,
            orig_prob_edge_pct=sp_orig_prob_edge_pct,
            min_gp=float(feat_row.get("min_team_gp") or 0.0),
            goalies_confirmed=bool(g_info.get("both_goalies_confirmed")),
            guardrail_reason=sp_guard,
        )
        sp_why = _elevator_pitch_spread(
            pick_team=sp_team,
            opp_team=sp_opp,
            pick_line=sp_line,
            pick_is_home=pick_home_sp,
            feats=feat_row,
            goalie_info=g_info,
            fair_prob=sp_prob,
            best_ev_pct=best_sp_ev,
            exp_margin=exp_margin,
            p_ot=p_ot,
            game_idx=idx,
        )

        # Evaluate Sportsbook + Exchange Totals
        ov_odds = g.get("over_odds")
        un_odds = g.get("under_odds")
        ev_ov_bk = ev_at_american_odds(p_ov_anc, ov_odds, prob_push=p_push_tot) * 100.0 if ov_odds is not None else -99.0
        ev_un_bk = ev_at_american_odds(p_un_anc, un_odds, prob_push=p_push_tot) * 100.0 if un_odds is not None else -99.0
        pick_over = ev_ov_bk >= ev_un_bk
        tot_book_ev = ev_ov_bk if pick_over else ev_un_bk
        tot_dir = "OVER" if pick_over else "UNDER"
        tot_strike = float(tot_line)
        tot_prob = p_ov_anc if pick_over else p_un_anc
        tot_odds = ov_odds if pick_over else un_odds
        tot_orig_p = p_ov_ori if pick_over else float(pr["orig_p_under"])
        tot_orig_book_ev = ev_at_american_odds(tot_orig_p, tot_odds, prob_push=p_push_tot) * 100.0 if tot_odds is not None else -99.0
        tot_orig_agrees = (tot_orig_book_ev > 0.0) if tot_odds is not None else (
            (exp_total > tot_strike) if pick_over else (exp_total < tot_strike)
        )

        all_tot_exch = [q for q in (k_match["total_quotes"] + nv_match["total_quotes"]) if q.get("is_main_line")]
        best_tot_exch = max(all_tot_exch, key=lambda x: x["ev_pct"]) if all_tot_exch else None
        best_tot_ev = max(tot_book_ev, float(best_tot_exch["ev_pct"]) if best_tot_exch else -99.0)
        tot_push_eff = p_push_tot
        tot_prob_edge_pct: float | None = None
        tot_orig_prob_edge_pct: float | None = None
        tot_book_ev_matched: float | None = tot_book_ev if tot_book_ev > -50 else None
        tot_orig_book_ev_matched: float | None = tot_orig_book_ev if tot_orig_book_ev > -50 else None
        if best_tot_exch and float(best_tot_exch["ev_pct"]) > tot_book_ev:
            tot_dir = str(best_tot_exch["direction"])
            tot_strike = float(best_tot_exch["line"])
            tot_prob = float(best_tot_exch["model_prob"])
            tot_odds = best_tot_exch["american_odds"]
            tot_push_eff = 0.0 if (tot_strike % 1.0) != 0 else p_push_tot
            non_p_eff = max(0.70, 1.0 - tot_push_eff)
            tot_prob_edge_pct = ((tot_prob / non_p_eff) - float(best_tot_exch["ask_price"])) * 100.0
            side_orig_p = p_ov_ori if tot_dir == "OVER" else float(pr["orig_p_under"])
            tot_orig_prob_edge_pct = ((side_orig_p / non_p_eff) - float(best_tot_exch["ask_price"])) * 100.0
            side_bk_odds = ov_odds if tot_dir == "OVER" else un_odds
            if side_bk_odds is not None and abs(tot_strike - float(tot_line)) < 0.01:
                tot_book_ev_matched = ev_at_american_odds(p_ov_anc if tot_dir == "OVER" else p_un_anc, side_bk_odds, prob_push=p_push_tot) * 100.0
                tot_orig_book_ev_matched = ev_at_american_odds(side_orig_p, side_bk_odds, prob_push=p_push_tot) * 100.0
                tot_orig_agrees = tot_orig_book_ev_matched > 0.0
            else:
                tot_book_ev_matched = None
                tot_orig_book_ev_matched = None
                tot_orig_agrees = (tot_orig_prob_edge_pct or 0.0) >= DEFAULT_MIN_ORIG_PROB_EDGE_PCT

        tot_guard = (
            "Low-line Under <= 5.5 guardrail (38.9% / -19.0% OOF ROI due to OT/empty-net floor)"
            if (tot_dir == "UNDER" and tot_strike <= 5.5)
            else ""
        )
        tot_tier, tot_tier_reason = _classify_nhl_tier(
            best_ev_pct=best_tot_ev if best_tot_ev > -50 else 0.0,
            book_ev_pct=tot_book_ev_matched,
            orig_agrees=tot_orig_agrees,
            prob_edge_pct=tot_prob_edge_pct,
            orig_prob_edge_pct=tot_orig_prob_edge_pct,
            min_gp=float(feat_row.get("min_team_gp") or 0.0),
            goalies_confirmed=bool(g_info.get("both_goalies_confirmed")),
            guardrail_reason=tot_guard,
        )
        tot_why = _elevator_pitch_total(
            direction=tot_dir,
            total_line=tot_strike,
            away_team=away,
            home_team=home,
            feats=feat_row,
            goalie_info=g_info,
            exp_total=exp_total,
            fair_prob=tot_prob,
            p_push=tot_push_eff,
        )

        games_out.append(
            {
                "game_id": g["espn_event_id"],
                "game_date": target_date,
                "tipoff_utc": g.get("tipoff_utc") or "",
                "state": g.get("state") or "pre",
                "status_detail": g.get("status_detail") or "",
                "away_team": away,
                "home_team": home,
                "away_abbr": away,
                "home_abbr": home,
                "away_name": team_full_name(away),
                "home_name": team_full_name(home),
                "matchup": f"{away} @ {home}",
                "away_score": g.get("away_score"),
                "home_score": g.get("home_score"),
                "goalies": g_info,
                "market": {
                    "provider": g.get("provider") or "",
                    "home_spread": home_sp,
                    "home_spread_odds": h_sp_odds,
                    "away_spread_odds": a_sp_odds,
                    "open_home_spread": g.get("open_home_spread"),
                    "total_line": tot_line,
                    "over_odds": ov_odds,
                    "under_odds": un_odds,
                    "open_total": g.get("open_total"),
                    "home_ml": g.get("home_ml"),
                    "away_ml": g.get("away_ml"),
                },
                "model": {
                    "lam_home_reg": round(lam_h, 3),
                    "lam_away_reg": round(lam_a, 3),
                    "en_prob_1goal": round(model.en_prob_1goal, 3),
                    "min_team_gp": int(round(float(feat_row.get("min_team_gp") or 0.0))),
                    "exp_home_goals": round(float(pr["orig_exp_home"]), 2),
                    "exp_away_goals": round(float(pr["orig_exp_away"]), 2),
                    "exp_total": round(exp_total, 2),
                    "exp_margin": round(exp_margin, 2),
                    "p_home_win": round(float(pr["orig_p_home_win"]), 4),
                    "p_ot": round(p_ot, 4),
                    "p_home_cover": round(p_hc_anc, 4),
                    "p_away_cover": round(p_ac_anc, 4),
                    "orig_p_home_cover": round(p_hc_ori, 4),
                    "p_over": round(p_ov_anc, 4),
                    "p_under": round(p_un_anc, 4),
                    "orig_p_over": round(p_ov_ori, 4),
                    "orig_p_under": round(float(pr["orig_p_under"]), 4),
                    "p_total_push": round(p_push_tot, 4),
                    "h_g_gsax60": round(float(feat_row.get("h_g_gsax60") or 0.0), 3),
                    "a_g_gsax60": round(float(feat_row.get("a_g_gsax60") or 0.0), 3),
                    "xg_5v5_diff": round(float(feat_row.get("xg_5v5_diff") or 0.0), 3),
                    "h_is_b2b": bool(feat_row.get("h_is_b2b")),
                    "a_is_b2b": bool(feat_row.get("a_is_b2b")),
                },
                "spread_rec": {
                    "side": "HOME" if pick_home_sp else "AWAY",
                    "team": sp_team,
                    "line": sp_line,
                    "label": f"{sp_team} {sp_line:+g}",
                    "fair_prob": round(sp_prob, 4),
                    "fair_odds": prob_to_american(sp_prob),
                    "book_odds": sp_odds,
                    "book_ev_pct": round(sp_book_ev_matched, 2) if sp_book_ev_matched is not None else None,
                    "orig_book_ev_pct": round(sp_orig_book_ev_matched, 2) if sp_orig_book_ev_matched is not None else None,
                    "prob_edge_pct": round(sp_prob_edge_pct, 2) if sp_prob_edge_pct is not None else None,
                    "best_ev_pct": round(best_sp_ev, 2) if best_sp_ev > -50 else 0.0,
                    "best_venue": best_sp_exch["venue"] if (best_sp_exch and float(best_sp_exch["ev_pct"]) > sp_book_ev) else (g.get("provider") or "Book"),
                    "best_odds": sp_odds,
                    "kelly_pct": round(fractional_kelly(sp_prob, sp_odds) * 100.0, 2) if sp_odds is not None else 0.0,
                    "tier": sp_tier,
                    "tier_reason": sp_tier_reason,
                    "orig_agrees": bool(sp_orig_agrees),
                    "goalies_confirmed": bool(g_info.get("both_goalies_confirmed")),
                    "why": sp_why,
                },
                "total_rec": {
                    "side": tot_dir,
                    "line": tot_strike,
                    "label": f"{tot_dir} {tot_strike:g}",
                    "fair_prob": round(tot_prob, 4),
                    "p_push": round(tot_push_eff, 4),
                    "fair_odds": prob_to_american(tot_prob / max(0.7, 1.0 - tot_push_eff)),
                    "book_odds": tot_odds,
                    "book_ev_pct": round(tot_book_ev_matched, 2) if tot_book_ev_matched is not None else None,
                    "orig_book_ev_pct": round(tot_orig_book_ev_matched, 2) if tot_orig_book_ev_matched is not None else None,
                    "prob_edge_pct": round(tot_prob_edge_pct, 2) if tot_prob_edge_pct is not None else None,
                    "best_ev_pct": round(best_tot_ev, 2) if best_tot_ev > -50 else 0.0,
                    "best_venue": best_tot_exch["venue"] if (best_tot_exch and float(best_tot_exch["ev_pct"]) > tot_book_ev) else (g.get("provider") or "Book"),
                    "best_odds": tot_odds,
                    "kelly_pct": round(fractional_kelly(tot_prob, tot_odds, prob_push=tot_push_eff) * 100.0, 2) if tot_odds is not None else 0.0,
                    "tier": tot_tier,
                    "tier_reason": tot_tier_reason,
                    "orig_agrees": bool(tot_orig_agrees),
                    "goalies_confirmed": bool(g_info.get("both_goalies_confirmed")),
                    "why": tot_why,
                },
                "kalshi": k_match,
                "novig": nv_match,
            }
        )

    n_pregame = sum(1 for x in games_out if str(x.get("state") or "") == "pre")
    payload = {
        "sport": "NHL",
        "slate_date": target_date,
        "dates_covered": [target_date],
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "n_games": len(games_out),
        "n_pregame": n_pregame,
        "n_goalies_confirmed": n_confirmed_goalies,
        "n_kalshi_matched": n_kalshi,
        "n_novig_matched": n_novig,
        "backtest_summary": bt_summary.get("calibration") or {},
        "games": games_out,
    }
    latest_p = ARTIFACTS_DIR / "live_slate_latest.json"
    latest_p.parent.mkdir(parents=True, exist_ok=True)
    latest_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload
