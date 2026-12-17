"""Zero-leakage NHL modeling dataset builder joining SDV schedules, boxscores, goalies, MoneyPuck xG, and ESPN odds."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable

import numpy as np
import pandas as pd

from nhl_model.config import DEFAULT_SEASONS, ODDS_SEASONS, normalize_nhl_team
from nhl_model.data.loader import (
    load_goalie_boxscores,
    load_moneypuck_team_games,
    load_schedules,
    load_team_boxscores,
    normalize_goalie_key,
)
from nhl_model.data.odds_loader import load_historical_odds
from nhl_model.features.ratings import NHLRatingsEngine
from nhl_model.models.pricing import devig_two_way


@dataclass
class NHLFeatureBundle:
    df: pd.DataFrame
    engine: NHLRatingsEngine
    n_games_processed: int
    n_odds_matched: int


def _prepare_moneypuck_by_game(mp_df: pd.DataFrame) -> dict[tuple[int, str], dict[str, float]]:
    """Aggregate MoneyPuck rows by `(game_id, team)` across `all`, `5on5`, `5on4`, `4on5` situations."""
    if mp_df.empty:
        return {}
    lookup: dict[tuple[int, str], dict[str, float]] = {}
    for row in mp_df.itertuples(index=False):
        key = (int(row.game_id), str(row.team))
        d = lookup.setdefault(key, {})
        sit = str(row.situation)
        if sit == "all":
            d["ice_time_all"] = float(getattr(row, "iceTime", 3600.0) or 3600.0)
            d["xgf_all"] = float(getattr(row, "flurryScoreVenueAdjustedxGoalsFor", np.nan))
            if np.isnan(d["xgf_all"]):
                d["xgf_all"] = float(getattr(row, "xGoalsFor", np.nan))
            d["xga_all"] = float(getattr(row, "flurryScoreVenueAdjustedxGoalsAgainst", np.nan))
            if np.isnan(d["xga_all"]):
                d["xga_all"] = float(getattr(row, "xGoalsAgainst", np.nan))
            d["hd_xgf"] = float(getattr(row, "highDangerxGoalsFor", np.nan))
            d["hd_xga"] = float(getattr(row, "highDangerxGoalsAgainst", np.nan))
            d["pen_drawn"] = float(getattr(row, "penaltiesAgainst", np.nan))
            d["pen_taken"] = float(getattr(row, "penaltiesFor", np.nan))
            d["sog_mp"] = float(getattr(row, "shotsOnGoalFor", np.nan))
        elif sit == "5on5":
            xgf = float(getattr(row, "flurryScoreVenueAdjustedxGoalsFor", np.nan))
            if np.isnan(xgf):
                xgf = float(getattr(row, "xGoalsFor", np.nan))
            d["xgf_5v5"] = xgf
            d["corsi_5v5"] = float(getattr(row, "corsiPercentage", 0.50) or 0.50)
        elif sit == "5on4":
            d["pp_xgf"] = float(getattr(row, "xGoalsFor", np.nan))
    return lookup


def _prepare_starters_by_game(gbox_df: pd.DataFrame) -> dict[tuple[int, str], dict[str, Any]]:
    """Extract starting goalie (`starter == True`) stats per `(game_id, team)`."""
    if gbox_df.empty:
        return {}
    starters = gbox_df[gbox_df["starter"] == True].copy()  # noqa: E712
    lookup: dict[tuple[int, str], dict[str, Any]] = {}
    for row in starters.itertuples(index=False):
        key = (int(row.game_id), str(row.team))
        lookup[key] = {
            "goalie_key": str(row.goalie_key or ""),
            "goalie_name": str(getattr(row, "player_name", "") or ""),
            "toi": float(getattr(row, "toi_min", 0.0) or 0.0),
            "sa": float(getattr(row, "shots_against", 0.0) or 0.0),
            "ga": float(getattr(row, "goals_against", 0.0) or 0.0),
        }
    return lookup


def _prepare_tbox_by_game(tbox_df: pd.DataFrame) -> dict[tuple[int, str], dict[str, float]]:
    if tbox_df.empty:
        return {}
    lookup: dict[tuple[int, str], dict[str, float]] = {}
    for row in tbox_df.itertuples(index=False):
        key = (int(row.game_id), str(row.team))
        lookup[key] = {
            "sog": float(getattr(row, "shots_on_goal", np.nan)),
            "ppg": float(getattr(row, "power_play_goals", np.nan)),
            "pim": float(getattr(row, "pim", np.nan)),
        }
    return lookup


def build_modeling_dataset(
    seasons: Iterable[int] = DEFAULT_SEASONS,
    *,
    odds_seasons: Iterable[int] = ODDS_SEASONS,
    refresh_current: bool = False,
) -> NHLFeatureBundle:
    """Build strictly chronological zero-leakage NHL modeling dataset + warmed `NHLRatingsEngine`."""
    sched = load_schedules(seasons, refresh_current=refresh_current)
    tbox = load_team_boxscores(seasons, refresh_current=refresh_current)
    gbox = load_goalie_boxscores(seasons, refresh_current=refresh_current)
    mp = load_moneypuck_team_games(seasons)
    odds = load_historical_odds(odds_seasons, schedule_df=sched, refresh_current=refresh_current)

    completed = sched[sched["completed"] == True].copy()  # noqa: E712
    completed = completed.sort_values(["game_date", "game_id"]).reset_index(drop=True)

    mp_map = _prepare_moneypuck_by_game(mp)
    starter_map = _prepare_starters_by_game(gbox)
    tbox_map = _prepare_tbox_by_game(tbox)
    odds_map: dict[int, dict[str, Any]] = {}
    if not odds.empty:
        for rec in odds.to_dict("records"):
            odds_map[int(rec["game_id"])] = rec

    engine = NHLRatingsEngine()
    rows: list[dict[str, Any]] = []
    n_odds = 0

    for row in completed.itertuples(index=False):
        gid = int(row.game_id)
        season = int(row.season)
        gdate = pd.Timestamp(row.game_date)
        gdate_str = str(row.game_date_str)
        h_team = str(row.home_team)
        a_team = str(row.away_team)
        h_score = float(row.home_score)
        a_score = float(row.away_score)
        is_playoff = str(getattr(row, "game_type", "R") or "R").upper() == "P"

        h_mp = mp_map.get((gid, h_team), {})
        a_mp = mp_map.get((gid, a_team), {})
        h_st = starter_map.get((gid, h_team), {})
        a_st = starter_map.get((gid, a_team), {})
        h_tb = tbox_map.get((gid, h_team), {})
        a_tb = tbox_map.get((gid, a_team), {})

        # Detect OT/SO cleanly via MoneyPuck iceTime > 3610s OR starter TOI > 60.2m + 1-goal margin
        ice_t = float(h_mp.get("ice_time_all") or a_mp.get("ice_time_all") or 0.0)
        max_g_toi = max(float(h_st.get("toi") or 0.0), float(a_st.get("toi") or 0.0))
        went_to_ot = 1.0 if (
            abs(h_score - a_score) == 1.0 and (ice_t > 3610.0 or max_g_toi > 60.2)
        ) else 0.0

        # Regulation score: in OT/SO both teams were tied at min(h_score, a_score) after 60 min!
        if went_to_ot > 0.5:
            h_reg_goals = float(min(h_score, a_score))
            a_reg_goals = float(min(h_score, a_score))
        else:
            h_reg_goals = h_score
            a_reg_goals = a_score

        # 1. SNAPSHOT strictly pre-game features BEFORE updating ratings with this game!
        feats = engine.snapshot_game_features(
            season=season,
            game_date=gdate,
            home_team=h_team,
            away_team=a_team,
            home_goalie_key=str(h_st.get("goalie_key") or ""),
            away_goalie_key=str(a_st.get("goalie_key") or ""),
            is_playoff=is_playoff,
        )

        # 2. Attach historical pre-game market odds (opening & closing kept strictly distinct!)
        od = odds_map.get(gid)
        if od is not None:
            n_odds += 1
        h_spread = od.get("home_spread") if od else np.nan
        h_sp_odds = od.get("home_spread_odds") if od else np.nan
        a_sp_odds = od.get("away_spread_odds") if od else np.nan
        open_h_spread = od.get("open_home_spread") if od else np.nan
        open_h_sp_odds = od.get("open_home_spread_odds") if od else np.nan
        open_a_sp_odds = od.get("open_away_spread_odds") if od else np.nan

        tot_line = od.get("total_line") if od else np.nan
        ov_odds = od.get("over_odds") if od else np.nan
        un_odds = od.get("under_odds") if od else np.nan
        open_tot = od.get("open_total") if od else np.nan
        open_ov_odds = od.get("open_over_odds") if od else np.nan
        open_un_odds = od.get("open_under_odds") if od else np.nan

        h_ml = od.get("home_ml") if od else np.nan
        a_ml = od.get("away_ml") if od else np.nan
        open_h_ml = od.get("open_home_ml") if od else np.nan
        open_a_ml = od.get("open_away_ml") if od else np.nan

        mkt_p_h_cov, mkt_p_a_cov = devig_two_way(h_sp_odds, a_sp_odds)
        open_p_h_cov, open_p_a_cov = devig_two_way(open_h_sp_odds, open_a_sp_odds)
        mkt_p_ov, mkt_p_un = devig_two_way(ov_odds, un_odds)
        open_p_ov, open_p_un = devig_two_way(open_ov_odds, open_un_odds)
        mkt_p_h_ml, _ = devig_two_way(h_ml, a_ml)
        open_p_h_ml, _ = devig_two_way(open_h_ml, open_a_ml)

        # Targets
        margin = h_score - a_score
        total_goals = h_score + a_score
        home_covered = (
            1.0 if (pd.notna(h_spread) and (margin + float(h_spread)) > 1e-9)
            else (0.0 if (pd.notna(h_spread) and (margin + float(h_spread)) < -1e-9) else np.nan)
        )
        over_hit = (
            1.0 if (pd.notna(tot_line) and total_goals > float(tot_line) + 1e-9)
            else (0.0 if (pd.notna(tot_line) and total_goals < float(tot_line) - 1e-9) else np.nan)
        )
        open_home_covered = (
            1.0 if (pd.notna(open_h_spread) and (margin + float(open_h_spread)) > 1e-9)
            else (0.0 if (pd.notna(open_h_spread) and (margin + float(open_h_spread)) < -1e-9) else np.nan)
        )
        open_over_hit = (
            1.0 if (pd.notna(open_tot) and total_goals > float(open_tot) + 1e-9)
            else (0.0 if (pd.notna(open_tot) and total_goals < float(open_tot) - 1e-9) else np.nan)
        )

        rec_out = {
            "game_id": gid,
            "season": season,
            "game_date": gdate,
            "game_date_str": gdate_str,
            "home_team": h_team,
            "away_team": a_team,
            "home_goalie_key": str(h_st.get("goalie_key") or ""),
            "away_goalie_key": str(a_st.get("goalie_key") or ""),
            "home_score": h_score,
            "away_score": a_score,
            "home_reg_goals": h_reg_goals,
            "away_reg_goals": a_reg_goals,
            "margin": margin,
            "total_goals": total_goals,
            "went_to_ot": went_to_ot,
            # Closing/current odds
            "home_spread": h_spread,
            "home_spread_odds": h_sp_odds,
            "away_spread_odds": a_sp_odds,
            "mkt_p_home_cover": mkt_p_h_cov if mkt_p_h_cov is not None else np.nan,
            "mkt_p_away_cover": mkt_p_a_cov if mkt_p_a_cov is not None else np.nan,
            "total_line": tot_line,
            "over_odds": ov_odds,
            "under_odds": un_odds,
            "mkt_p_over": mkt_p_ov if mkt_p_ov is not None else np.nan,
            "mkt_p_under": mkt_p_un if mkt_p_un is not None else np.nan,
            "home_ml": h_ml,
            "away_ml": a_ml,
            "mkt_p_home_ml": mkt_p_h_ml if mkt_p_h_ml is not None else np.nan,
            # Opening odds (kept strictly separate for opening-line CLV backtesting!)
            "open_home_spread": open_h_spread,
            "open_home_spread_odds": open_h_sp_odds,
            "open_away_spread_odds": open_a_sp_odds,
            "open_p_home_cover": open_p_h_cov if open_p_h_cov is not None else np.nan,
            "open_p_away_cover": open_p_a_cov if open_p_a_cov is not None else np.nan,
            "open_total": open_tot,
            "open_over_odds": open_ov_odds,
            "open_under_odds": open_un_odds,
            "open_p_over": open_p_ov if open_p_ov is not None else np.nan,
            "open_p_under": open_p_un if open_p_un is not None else np.nan,
            "open_p_home_ml": open_p_h_ml if open_p_h_ml is not None else np.nan,
            # Targets
            "home_covered": home_covered,
            "over_hit": over_hit,
            "open_home_covered": open_home_covered,
            "open_over_hit": open_over_hit,
            **feats,
        }
        rows.append(rec_out)

        # 3. UPDATE ratings strictly AFTER snapshotting!
        engine.update_with_game(
            {
                "season": season,
                "game_date": gdate,
                "home_team": h_team,
                "away_team": a_team,
                "home_score": h_score,
                "away_score": a_score,
                "went_to_ot": went_to_ot,
                "h_xgf_5v5": h_mp.get("xgf_5v5"),
                "a_xgf_5v5": a_mp.get("xgf_5v5"),
                "h_xgf_all": h_mp.get("xgf_all"),
                "a_xgf_all": a_mp.get("xgf_all"),
                "h_hd_xgf": h_mp.get("hd_xgf"),
                "a_hd_xgf": a_mp.get("hd_xgf"),
                "h_corsi_5v5": h_mp.get("corsi_5v5"),
                "h_sog": h_tb.get("sog") if pd.notna(h_tb.get("sog")) else h_mp.get("sog_mp"),
                "a_sog": a_tb.get("sog") if pd.notna(a_tb.get("sog")) else a_mp.get("sog_mp"),
                "h_pp_xgf": h_mp.get("pp_xgf"),
                "a_pp_xgf": a_mp.get("pp_xgf"),
                "h_pen_drawn": h_mp.get("pen_drawn"),
                "a_pen_drawn": a_mp.get("pen_drawn"),
                "home_goalie_key": h_st.get("goalie_key"),
                "home_goalie_toi": h_st.get("toi"),
                "home_goalie_sa": h_st.get("sa"),
                "home_goalie_ga": h_st.get("ga"),
                "away_goalie_key": a_st.get("goalie_key"),
                "away_goalie_toi": a_st.get("toi"),
                "away_goalie_sa": a_st.get("sa"),
                "away_goalie_ga": a_st.get("ga"),
            }
        )

    df = pd.DataFrame(rows)
    return NHLFeatureBundle(
        df=df,
        engine=engine,
        n_games_processed=len(df),
        n_odds_matched=n_odds,
    )


def build_live_game_feature_row(
    engine: NHLRatingsEngine,
    *,
    season: int,
    game_date_str: str,
    home_team: str,
    away_team: str,
    home_goalie_name: str = "",
    away_goalie_name: str = "",
    home_spread: float | None = None,
    home_spread_odds: float | None = None,
    away_spread_odds: float | None = None,
    total_line: float | None = None,
    over_odds: float | None = None,
    under_odds: float | None = None,
    home_ml: float | None = None,
    away_ml: float | None = None,
    is_playoff: bool = False,
) -> dict[str, Any]:
    """Assemble an identical strictly pre-game feature dict for a live upcoming NHL game."""
    feats = engine.snapshot_game_features(
        season=season,
        game_date=pd.Timestamp(game_date_str),
        home_team=normalize_nhl_team(home_team),
        away_team=normalize_nhl_team(away_team),
        home_goalie_key=normalize_goalie_key(home_goalie_name),
        away_goalie_key=normalize_goalie_key(away_goalie_name),
        is_playoff=is_playoff,
    )
    mkt_p_h_cov, mkt_p_a_cov = devig_two_way(home_spread_odds, away_spread_odds)
    mkt_p_ov, mkt_p_un = devig_two_way(over_odds, under_odds)
    mkt_p_h_ml, _ = devig_two_way(home_ml, away_ml)
    return {
        "home_spread": home_spread if home_spread is not None else np.nan,
        "home_spread_odds": home_spread_odds if home_spread_odds is not None else np.nan,
        "away_spread_odds": away_spread_odds if away_spread_odds is not None else np.nan,
        "mkt_p_home_cover": mkt_p_h_cov if mkt_p_h_cov is not None else np.nan,
        "mkt_p_away_cover": mkt_p_a_cov if mkt_p_a_cov is not None else np.nan,
        "total_line": total_line if total_line is not None else np.nan,
        "over_odds": over_odds if over_odds is not None else np.nan,
        "under_odds": under_odds if under_odds is not None else np.nan,
        "mkt_p_over": mkt_p_ov if mkt_p_ov is not None else np.nan,
        "mkt_p_under": mkt_p_un if mkt_p_un is not None else np.nan,
        "mkt_p_home_ml": mkt_p_h_ml if mkt_p_h_ml is not None else np.nan,
        **feats,
    }
