"""Strictly pre-game sequential NHL Team xG/Special-Teams Ratings, Goalie GSAx, and Schedule/Travel Engine.

ANTI-LEAKAGE GUARANTEE:
- Every team rating, rolling EWM, goalie GSAx/60, backup flag, and schedule/rest/travel feature is
  snapshotted STRICTLY BEFORE updating state with the target game's outcome or boxscore!
- Off-season mean reversion is applied automatically whenever `season` advances.
"""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any

import numpy as np
import pandas as pd

from nhl_model.config import (
    NHL_LEAGUE_AVG_GOALS_PER_TEAM,
    NHL_LEAGUE_AVG_REG_GOALS_PER_TEAM,
    arena_distance_miles,
    arena_elevation_ft,
    arena_tz_offset,
    normalize_nhl_team,
)
from nhl_model.data.loader import normalize_goalie_key


@dataclass
class TeamState:
    # Opponent-adjusted Kalman/Elo ratings (centered around league average ~2.40 5v5 xG / ~3.08 total goals)
    off_xg_5v5: float = 2.35
    def_xg_5v5: float = 2.35
    off_goals: float = NHL_LEAGUE_AVG_GOALS_PER_TEAM
    def_goals: float = NHL_LEAGUE_AVG_GOALS_PER_TEAM
    pp_rate: float = 0.62     # PP goals / xG per game
    pk_rate: float = 0.62     # PK goals / xG allowed per game
    elo: float = 1500.0
    gp_season: int = 0
    gp_total: int = 0

    # Lagged rolling histories (strictly prior games only!)
    hist_xgf_5v5: deque = field(default_factory=lambda: deque(maxlen=25))
    hist_xga_5v5: deque = field(default_factory=lambda: deque(maxlen=25))
    hist_hd_xgf: deque = field(default_factory=lambda: deque(maxlen=25))
    hist_hd_xga: deque = field(default_factory=lambda: deque(maxlen=25))
    hist_corsi: deque = field(default_factory=lambda: deque(maxlen=25))
    hist_sog_for: deque = field(default_factory=lambda: deque(maxlen=25))
    hist_sog_ag: deque = field(default_factory=lambda: deque(maxlen=25))
    hist_gf: deque = field(default_factory=lambda: deque(maxlen=25))
    hist_ga: deque = field(default_factory=lambda: deque(maxlen=25))
    hist_xgf_all: deque = field(default_factory=lambda: deque(maxlen=25))
    hist_xga_all: deque = field(default_factory=lambda: deque(maxlen=25))
    hist_pen_drawn: deque = field(default_factory=lambda: deque(maxlen=25))
    hist_pen_taken: deque = field(default_factory=lambda: deque(maxlen=25))
    hist_pp_xgf: deque = field(default_factory=lambda: deque(maxlen=25))
    hist_pk_xga: deque = field(default_factory=lambda: deque(maxlen=25))
    hist_ot: deque = field(default_factory=lambda: deque(maxlen=25))

    # Schedule & travel tracking
    recent_game_dates: deque = field(default_factory=lambda: deque(maxlen=10))
    last_venue_team: str = ""
    goalie_starts_season: dict[str, int] = field(default_factory=dict)

    def regress_offseason(self) -> None:
        """Apply empirically calibrated between-season regression toward NHL league means."""
        self.off_xg_5v5 = 0.62 * self.off_xg_5v5 + 0.38 * 2.35
        self.def_xg_5v5 = 0.62 * self.def_xg_5v5 + 0.38 * 2.35
        self.off_goals = 0.55 * self.off_goals + 0.45 * NHL_LEAGUE_AVG_GOALS_PER_TEAM
        self.def_goals = 0.55 * self.def_goals + 0.45 * NHL_LEAGUE_AVG_GOALS_PER_TEAM
        self.pp_rate = 0.55 * self.pp_rate + 0.45 * 0.62
        self.pk_rate = 0.55 * self.pk_rate + 0.45 * 0.62
        self.elo = 0.65 * self.elo + 0.35 * 1500.0
        self.gp_season = 0
        self.goalie_starts_season = {}
        self.recent_game_dates.clear()
        self.last_venue_team = ""


@dataclass
class GoalieState:
    starts_career: int = 0
    starts_season: int = 0
    toi_total: float = 0.0
    gsax_total: float = 0.0        # cumulative (expected_ga - actual_ga)
    shots_faced: float = 0.0
    goals_allowed: float = 0.0
    exp_goals_against: float = 0.0
    recent_gsax: deque = field(default_factory=lambda: deque(maxlen=10))
    last_start_date: pd.Timestamp | None = None

    def regress_offseason(self) -> None:
        # Goalie GSAx has ~0.40 year-to-year repeatability; keep regressed prior career base
        self.gsax_total *= 0.45
        self.toi_total *= 0.45
        self.shots_faced *= 0.45
        self.goals_allowed *= 0.45
        self.exp_goals_against *= 0.45
        self.starts_season = 0
        self.last_start_date = None

    def shrunk_gsax_per60(self, prior_starts: float = 14.0) -> float:
        """Empirical-Bayes shrunk GSAx per 60 minutes (shrinks small samples smoothly toward 0.0)."""
        eff_games = self.toi_total / 60.0
        if eff_games <= 0.1:
            return 0.0
        return float(self.gsax_total / (eff_games + prior_starts))

    def shrunk_sv_above_exp(self, prior_shots: float = 400.0) -> float:
        if self.shots_faced <= 1.0:
            return 0.0
        actual_sv = (self.shots_faced - self.goals_allowed) / self.shots_faced
        exp_sv = (self.shots_faced - self.exp_goals_against) / self.shots_faced
        weight = self.shots_faced / (self.shots_faced + prior_shots)
        return float((actual_sv - exp_sv) * weight)

    def recent5_gsax_per_game(self) -> float:
        if not self.recent_gsax:
            return 0.0
        vals = list(self.recent_gsax)[-5:]
        return float(np.mean(vals)) * (len(vals) / (len(vals) + 4.0))


def _ewm_mean(vals: deque, span: int, default: float) -> float:
    if not vals:
        return default
    arr = np.asarray(vals, dtype=np.float64)
    if len(arr) == 1:
        return float(arr[0])
    alpha = 2.0 / (span + 1.0)
    w = (1.0 - alpha) ** np.arange(len(arr) - 1, -1, -1)
    return float(np.dot(arr, w) / w.sum())


def _schedule_fatigue(
    ts: TeamState,
    game_date: pd.Timestamp,
    venue_team: str,
    is_home: bool,
) -> dict[str, float]:
    dates = list(ts.recent_game_dates)
    if not dates:
        rest_days = 4.0
        g_in_4 = 0
        g_in_6 = 0
    else:
        last_dt = dates[-1]
        diff = int((game_date - last_dt).days)
        rest_days = float(max(0, min(diff - 1, 7)))  # 0 = back-to-back, 1 = 1 day rest
        g_in_4 = sum(1 for d in dates if 0 < (game_date - d).days <= 3)
        g_in_6 = sum(1 for d in dates if 0 < (game_date - d).days <= 5)

    is_b2b = 1.0 if (dates and (game_date - dates[-1]).days == 1) else 0.0
    is_road_b2b = 1.0 if (is_b2b > 0.5 and not is_home) else 0.0
    is_3in4 = 1.0 if g_in_4 >= 2 else 0.0
    is_4in6 = 1.0 if g_in_6 >= 3 else 0.0

    prev_loc = ts.last_venue_team or venue_team
    travel_mi = arena_distance_miles(prev_loc, venue_team) if dates and (game_date - dates[-1]).days <= 5 else 0.0
    tz_shift = float(abs(arena_tz_offset(venue_team) - arena_tz_offset(prev_loc))) if dates and (game_date - dates[-1]).days <= 4 else 0.0

    return {
        "rest_days": rest_days,
        "is_b2b": is_b2b,
        "is_road_b2b": is_road_b2b,
        "is_3in4": is_3in4,
        "is_4in6": is_4in6,
        "travel_miles": travel_mi,
        "tz_shift": tz_shift,
    }


class NHLRatingsEngine:
    """Sequential, zero-leakage NHL team + goalie + schedule state tracker."""

    def __init__(self) -> None:
        self.teams: dict[str, TeamState] = defaultdict(TeamState)
        self.goalies: dict[str, GoalieState] = defaultdict(GoalieState)
        self.current_season: int | None = None

    def advance_season_if_needed(self, season: int) -> None:
        if self.current_season is not None and int(season) > self.current_season:
            for ts in self.teams.values():
                ts.regress_offseason()
            for gs in self.goalies.values():
                gs.regress_offseason()
        self.current_season = int(season)

    def _goalie_features(
        self,
        team_abbr: str,
        goalie_key: str,
        game_date: pd.Timestamp,
    ) -> dict[str, float]:
        ts = self.teams[team_abbr]
        gkey = goalie_key or ""
        gs = self.goalies.get(gkey) if gkey else None
        if gs is None:
            return {
                "gsax_per60": 0.0,
                "sv_above_exp": 0.0,
                "recent5_gsax": 0.0,
                "starts_season": 0.0,
                "is_backup": 0.0,
                "g_rest_days": 3.0,
                "g_b2b": 0.0,
            }
        team_gp = max(ts.gp_season, 0)
        g_team_starts = ts.goalie_starts_season.get(gkey, 0)
        share = (g_team_starts / team_gp) if team_gp >= 8 else 0.5
        is_backup = 1.0 if (team_gp >= 8 and share < 0.38) else 0.0
        if gs.last_start_date is not None:
            g_diff = int((game_date - gs.last_start_date).days)
            g_rest = float(max(0, min(g_diff - 1, 10)))
            g_b2b = 1.0 if g_diff == 1 else 0.0
        else:
            g_rest = 4.0
            g_b2b = 0.0
        return {
            "gsax_per60": gs.shrunk_gsax_per60(),
            "sv_above_exp": gs.shrunk_sv_above_exp(),
            "recent5_gsax": gs.recent5_gsax_per_game(),
            "starts_season": float(gs.starts_season),
            "is_backup": is_backup,
            "g_rest_days": g_rest,
            "g_b2b": g_b2b,
        }

    def snapshot_game_features(
        self,
        *,
        season: int,
        game_date: pd.Timestamp,
        home_team: str,
        away_team: str,
        home_goalie_key: str = "",
        away_goalie_key: str = "",
        is_playoff: bool = False,
    ) -> dict[str, float]:
        """Compute strictly pre-game feature vector for a matchup BEFORE observing the game result."""
        self.advance_season_if_needed(season)
        h_code = normalize_nhl_team(home_team)
        a_code = normalize_nhl_team(away_team)
        ht = self.teams[h_code]
        at = self.teams[a_code]

        # Rolling EWMs (10-game short-term + 25-game medium-term)
        h_xgf10 = _ewm_mean(ht.hist_xgf_5v5, 10, ht.off_xg_5v5)
        h_xga10 = _ewm_mean(ht.hist_xga_5v5, 10, ht.def_xg_5v5)
        a_xgf10 = _ewm_mean(at.hist_xgf_5v5, 10, at.off_xg_5v5)
        a_xga10 = _ewm_mean(at.hist_xga_5v5, 10, at.def_xg_5v5)

        h_xgf25 = _ewm_mean(ht.hist_xgf_5v5, 25, ht.off_xg_5v5)
        h_xga25 = _ewm_mean(ht.hist_xga_5v5, 25, ht.def_xg_5v5)
        a_xgf25 = _ewm_mean(at.hist_xgf_5v5, 25, at.off_xg_5v5)
        a_xga25 = _ewm_mean(at.hist_xga_5v5, 25, at.def_xg_5v5)

        h_hd_f = _ewm_mean(ht.hist_hd_xgf, 15, 1.05)
        h_hd_a = _ewm_mean(ht.hist_hd_xga, 15, 1.05)
        a_hd_f = _ewm_mean(at.hist_hd_xgf, 15, 1.05)
        a_hd_a = _ewm_mean(at.hist_hd_xga, 15, 1.05)

        h_corsi = _ewm_mean(ht.hist_corsi, 15, 0.50)
        a_corsi = _ewm_mean(at.hist_corsi, 15, 0.50)

        h_sog_f = _ewm_mean(ht.hist_sog_for, 15, 30.0)
        h_sog_a = _ewm_mean(ht.hist_sog_ag, 15, 30.0)
        a_sog_f = _ewm_mean(at.hist_sog_for, 15, 30.0)
        a_sog_a = _ewm_mean(at.hist_sog_ag, 15, 30.0)

        h_gf15 = _ewm_mean(ht.hist_gf, 15, ht.off_goals)
        h_ga15 = _ewm_mean(ht.hist_ga, 15, ht.def_goals)
        a_gf15 = _ewm_mean(at.hist_gf, 15, at.off_goals)
        a_ga15 = _ewm_mean(at.hist_ga, 15, at.def_goals)

        h_xgf_all = _ewm_mean(ht.hist_xgf_all, 15, 3.05)
        h_xga_all = _ewm_mean(ht.hist_xga_all, 15, 3.05)
        a_xgf_all = _ewm_mean(at.hist_xgf_all, 15, 3.05)
        a_xga_all = _ewm_mean(at.hist_xga_all, 15, 3.05)

        # Shooting luck / finishing regression (goals - xG over last 15 games)
        h_fin_resid = h_gf15 - h_xgf_all
        a_fin_resid = a_gf15 - a_xgf_all
        h_def_luck = h_xga_all - h_ga15
        a_def_luck = a_xga_all - a_ga15

        # Special teams & penalty environment
        h_pp_xg = _ewm_mean(ht.hist_pp_xgf, 20, ht.pp_rate)
        h_pk_xg = _ewm_mean(ht.hist_pk_xga, 20, ht.pk_rate)
        a_pp_xg = _ewm_mean(at.hist_pp_xgf, 20, at.pp_rate)
        a_pk_xg = _ewm_mean(at.hist_pk_xga, 20, at.pk_rate)
        h_pen_drawn = _ewm_mean(ht.hist_pen_drawn, 20, 3.1)
        h_pen_taken = _ewm_mean(ht.hist_pen_taken, 20, 3.1)
        a_pen_drawn = _ewm_mean(at.hist_pen_drawn, 20, 3.1)
        a_pen_taken = _ewm_mean(at.hist_pen_taken, 20, 3.1)

        # Expected special teams goals for each side
        h_st_exp = 0.5 * (h_pp_xg + a_pk_xg) * (0.5 * (h_pen_drawn + a_pen_taken) / 3.1)
        a_st_exp = 0.5 * (a_pp_xg + h_pk_xg) * (0.5 * (a_pen_drawn + h_pen_taken) / 3.1)

        # Schedule, rest, travel, altitude
        h_sched = _schedule_fatigue(ht, game_date, h_code, is_home=True)
        a_sched = _schedule_fatigue(at, game_date, h_code, is_home=False)
        elev_ft = float(arena_elevation_ft(h_code))
        high_alt_vis_b2b = 1.0 if (elev_ft >= 4000.0 and a_sched["is_b2b"] > 0.5) else 0.0

        # Starting Goalie GSAx & Backup/Fatigue flags
        hg = self._goalie_features(h_code, home_goalie_key, game_date)
        ag = self._goalie_features(a_code, away_goalie_key, game_date)

        # Structural Hockey Expected Scoring Rates (pure pre-game prior!)
        h_5v5_exp = 0.5 * (ht.off_xg_5v5 + at.def_xg_5v5)
        a_5v5_exp = 0.5 * (at.off_xg_5v5 + ht.def_xg_5v5)
        # Goalie adjustment subtracts opponent goalie GSAx/60 from team's expected scoring
        prior_home_goals = max(1.4, h_5v5_exp + h_st_exp + 0.11 - 0.85 * ag["gsax_per60"])
        prior_away_goals = max(1.3, a_5v5_exp + a_st_exp - 0.11 - 0.85 * hg["gsax_per60"])

        h_ot_rate = _ewm_mean(ht.hist_ot, 25, 0.23)
        a_ot_rate = _ewm_mean(at.hist_ot, 25, 0.23)

        return {
            # Opponent-adjusted ratings
            "h_off_xg_5v5": ht.off_xg_5v5,
            "h_def_xg_5v5": ht.def_xg_5v5,
            "a_off_xg_5v5": at.off_xg_5v5,
            "a_def_xg_5v5": at.def_xg_5v5,
            "xg_5v5_diff": (ht.off_xg_5v5 - ht.def_xg_5v5) - (at.off_xg_5v5 - at.def_xg_5v5),
            "xg_5v5_sum": ht.off_xg_5v5 + ht.def_xg_5v5 + at.off_xg_5v5 + at.def_xg_5v5,
            "h_off_goals": ht.off_goals,
            "h_def_goals": ht.def_goals,
            "a_off_goals": at.off_goals,
            "a_def_goals": at.def_goals,
            "goals_rating_diff": (ht.off_goals - ht.def_goals) - (at.off_goals - at.def_goals),
            "goals_rating_sum": 0.5 * (ht.off_goals + at.def_goals + at.off_goals + ht.def_goals),
            "elo_diff": ht.elo - at.elo,
            "prior_home_goals": prior_home_goals,
            "prior_away_goals": prior_away_goals,
            "prior_margin": prior_home_goals - prior_away_goals,
            "prior_total": prior_home_goals + prior_away_goals,
            # Rolling 5v5 & High-Danger & Shots
            "xg_diff_10": (h_xgf10 - h_xga10) - (a_xgf10 - a_xga10),
            "xg_sum_10": 0.5 * (h_xgf10 + a_xga10 + a_xgf10 + h_xga10),
            "xg_diff_25": (h_xgf25 - h_xga25) - (a_xgf25 - a_xga25),
            "xg_sum_25": 0.5 * (h_xgf25 + a_xga25 + a_xgf25 + h_xga25),
            "hd_xg_diff": (h_hd_f - h_hd_a) - (a_hd_f - a_hd_a),
            "hd_xg_sum": 0.5 * (h_hd_f + a_hd_a + a_hd_f + h_hd_a),
            "corsi_diff": h_corsi - a_corsi,
            "sog_diff": (h_sog_f - h_sog_a) - (a_sog_f - a_sog_a),
            "sog_sum": 0.5 * (h_sog_f + a_sog_a + a_sog_f + h_sog_a),
            "fin_resid_diff": h_fin_resid - a_fin_resid,
            "fin_resid_sum": h_fin_resid + a_fin_resid,
            "def_luck_diff": h_def_luck - a_def_luck,
            # Special teams
            "h_st_exp": h_st_exp,
            "a_st_exp": a_st_exp,
            "st_diff": h_st_exp - a_st_exp,
            "st_sum": h_st_exp + a_st_exp,
            "pen_env_sum": 0.5 * (h_pen_drawn + a_pen_taken + a_pen_drawn + h_pen_taken),
            # Goalies
            "h_g_gsax60": hg["gsax_per60"],
            "a_g_gsax60": ag["gsax_per60"],
            "goalie_gsax_diff": hg["gsax_per60"] - ag["gsax_per60"],
            "goalie_gsax_sum": hg["gsax_per60"] + ag["gsax_per60"],
            "goalie_sv_above_diff": hg["sv_above_exp"] - ag["sv_above_exp"],
            "goalie_sv_above_sum": hg["sv_above_exp"] + ag["sv_above_exp"],
            "goalie_recent5_diff": hg["recent5_gsax"] - ag["recent5_gsax"],
            "goalie_recent5_sum": hg["recent5_gsax"] + ag["recent5_gsax"],
            "h_is_backup": hg["is_backup"],
            "a_is_backup": ag["is_backup"],
            "backup_diff": ag["is_backup"] - hg["is_backup"],  # positive favors home!
            "backup_sum": hg["is_backup"] + ag["is_backup"],
            "h_g_b2b": hg["g_b2b"],
            "a_g_b2b": ag["g_b2b"],
            # Schedule / fatigue / travel / altitude
            "h_rest_days": h_sched["rest_days"],
            "a_rest_days": a_sched["rest_days"],
            "rest_diff": h_sched["rest_days"] - a_sched["rest_days"],
            "h_is_b2b": h_sched["is_b2b"],
            "a_is_b2b": a_sched["is_b2b"],
            "b2b_diff": a_sched["is_b2b"] - h_sched["is_b2b"],  # positive favors home!
            "a_is_road_b2b": a_sched["is_road_b2b"],
            "h_3in4": h_sched["is_3in4"],
            "a_3in4": a_sched["is_3in4"],
            "h_4in6": h_sched["is_4in6"],
            "a_4in6": a_sched["is_4in6"],
            "away_travel_miles": a_sched["travel_miles"],
            "away_tz_shift": a_sched["tz_shift"],
            "altitude_ft": elev_ft,
            "high_alt_vis_b2b": high_alt_vis_b2b,
            # Game context
            "ot_propensity": 0.5 * (h_ot_rate + a_ot_rate),
            "min_team_gp": float(min(ht.gp_season, at.gp_season)),
            "season_progress": float(min(1.0, 0.5 * (ht.gp_season + at.gp_season) / 82.0)),
            "is_playoff": 1.0 if is_playoff else 0.0,
        }

    def update_with_game(self, game: dict[str, Any]) -> None:
        """Update team & goalie state strictly AFTER snapshotting pre-game features."""
        season = int(game["season"])
        self.advance_season_if_needed(season)
        gdate = pd.Timestamp(game["game_date"])
        h_code = normalize_nhl_team(game["home_team"])
        a_code = normalize_nhl_team(game["away_team"])
        ht = self.teams[h_code]
        at = self.teams[a_code]

        h_goals = float(game["home_score"])
        a_goals = float(game["away_score"])
        is_ot = float(game.get("went_to_ot", 0.0))

        # 5v5 xG (fallback to goals*0.76 if MoneyPuck missing for a game)
        h_xg_5v5 = float(game.get("h_xgf_5v5") if pd.notna(game.get("h_xgf_5v5")) else h_goals * 0.76)
        a_xg_5v5 = float(game.get("a_xgf_5v5") if pd.notna(game.get("a_xgf_5v5")) else a_goals * 0.76)
        h_xg_all = float(game.get("h_xgf_all") if pd.notna(game.get("h_xgf_all")) else h_goals)
        a_xg_all = float(game.get("a_xgf_all") if pd.notna(game.get("a_xgf_all")) else a_goals)
        h_hd_xg = float(game.get("h_hd_xgf") if pd.notna(game.get("h_hd_xgf")) else h_xg_all * 0.34)
        a_hd_xg = float(game.get("a_hd_xgf") if pd.notna(game.get("a_hd_xgf")) else a_xg_all * 0.34)
        h_corsi = float(game.get("h_corsi_5v5") if pd.notna(game.get("h_corsi_5v5")) else 0.50)
        h_sog = float(game.get("h_sog") if pd.notna(game.get("h_sog")) else 30.0)
        a_sog = float(game.get("a_sog") if pd.notna(game.get("a_sog")) else 30.0)
        h_pp_xg = float(game.get("h_pp_xgf") if pd.notna(game.get("h_pp_xgf")) else 0.62)
        a_pp_xg = float(game.get("a_pp_xgf") if pd.notna(game.get("a_pp_xgf")) else 0.62)
        h_pen_drawn = float(game.get("h_pen_drawn") if pd.notna(game.get("h_pen_drawn")) else 3.1)
        a_pen_drawn = float(game.get("a_pen_drawn") if pd.notna(game.get("a_pen_drawn")) else 3.1)

        # Opponent-adjusted Kalman-style updates
        lr_xg = 0.065 if ht.gp_season >= 12 else 0.095
        lr_g = 0.045 if ht.gp_season >= 12 else 0.070
        lr_st = 0.055

        exp_h_xg = 0.5 * (ht.off_xg_5v5 + at.def_xg_5v5) + 0.06
        exp_a_xg = 0.5 * (at.off_xg_5v5 + ht.def_xg_5v5) - 0.06
        err_h_xg = float(np.clip(h_xg_5v5 - exp_h_xg, -2.5, 2.5))
        err_a_xg = float(np.clip(a_xg_5v5 - exp_a_xg, -2.5, 2.5))

        ht.off_xg_5v5 += lr_xg * err_h_xg
        at.def_xg_5v5 += lr_xg * err_h_xg
        at.off_xg_5v5 += lr_xg * err_a_xg
        ht.def_xg_5v5 += lr_xg * err_a_xg

        exp_h_g = 0.5 * (ht.off_goals + at.def_goals) + 0.11
        exp_a_g = 0.5 * (at.off_goals + ht.def_goals) - 0.11
        err_h_g = float(np.clip(h_goals - exp_h_g, -4.0, 4.0))
        err_a_g = float(np.clip(a_goals - exp_a_g, -4.0, 4.0))

        ht.off_goals += lr_g * err_h_g
        at.def_goals += lr_g * err_h_g
        at.off_goals += lr_g * err_a_g
        ht.def_goals += lr_g * err_a_g

        ht.pp_rate += lr_st * float(np.clip(h_pp_xg - 0.5 * (ht.pp_rate + at.pk_rate), -1.5, 1.5))
        at.pk_rate += lr_st * float(np.clip(h_pp_xg - 0.5 * (ht.pp_rate + at.pk_rate), -1.5, 1.5))
        at.pp_rate += lr_st * float(np.clip(a_pp_xg - 0.5 * (at.pp_rate + ht.pk_rate), -1.5, 1.5))
        ht.pk_rate += lr_st * float(np.clip(a_pp_xg - 0.5 * (at.pp_rate + ht.pk_rate), -1.5, 1.5))

        # Elo update (OT/SO wins receive reduced margin credit)
        p_elo_h = 1.0 / (1.0 + 10.0 ** (-((ht.elo + 28.0) - at.elo) / 400.0))
        actual_h = 1.0 if h_goals > a_goals else 0.0
        margin_mult = 0.70 if is_ot > 0.5 else (1.0 + 0.18 * min(abs(h_goals - a_goals) - 1.0, 3.0))
        k_elo = 16.0 * margin_mult
        ht.elo += k_elo * (actual_h - p_elo_h)
        at.elo -= k_elo * (actual_h - p_elo_h)

        # Append rolling histories
        ht.hist_xgf_5v5.append(h_xg_5v5)
        ht.hist_xga_5v5.append(a_xg_5v5)
        at.hist_xgf_5v5.append(a_xg_5v5)
        at.hist_xga_5v5.append(h_xg_5v5)

        ht.hist_hd_xgf.append(h_hd_xg)
        ht.hist_hd_xga.append(a_hd_xg)
        at.hist_hd_xgf.append(a_hd_xg)
        at.hist_hd_xga.append(h_hd_xg)

        ht.hist_corsi.append(h_corsi)
        at.hist_corsi.append(1.0 - h_corsi)

        ht.hist_sog_for.append(h_sog)
        ht.hist_sog_ag.append(a_sog)
        at.hist_sog_for.append(a_sog)
        at.hist_sog_ag.append(h_sog)

        ht.hist_gf.append(h_goals)
        ht.hist_ga.append(a_goals)
        at.hist_gf.append(a_goals)
        at.hist_ga.append(h_goals)

        ht.hist_xgf_all.append(h_xg_all)
        ht.hist_xga_all.append(a_xg_all)
        at.hist_xgf_all.append(a_xg_all)
        at.hist_xga_all.append(h_xg_all)

        ht.hist_pp_xgf.append(h_pp_xg)
        ht.hist_pk_xga.append(a_pp_xg)
        at.hist_pp_xgf.append(a_pp_xg)
        at.hist_pk_xga.append(h_pp_xg)

        ht.hist_pen_drawn.append(h_pen_drawn)
        ht.hist_pen_taken.append(a_pen_drawn)
        at.hist_pen_drawn.append(a_pen_drawn)
        at.hist_pen_taken.append(h_pen_drawn)

        ht.hist_ot.append(is_ot)
        at.hist_ot.append(is_ot)

        ht.gp_season += 1
        ht.gp_total += 1
        at.gp_season += 1
        at.gp_total += 1
        ht.recent_game_dates.append(gdate)
        at.recent_game_dates.append(gdate)
        ht.last_venue_team = h_code
        at.last_venue_team = h_code

        # Update Starting Goalies' GSAx (prorating team xGA by goalie's share of shots faced)
        for side_prefix, team_state, opp_xg_all, team_sog_ag in (
            ("home", ht, a_xg_all, a_sog),
            ("away", at, h_xg_all, h_sog),
        ):
            gkey = str(game.get(f"{side_prefix}_goalie_key") or "").strip()
            if not gkey:
                continue
            g_toi = float(game.get(f"{side_prefix}_goalie_toi") or 0.0)
            g_sa = float(game.get(f"{side_prefix}_goalie_sa") or 0.0)
            g_ga = float(game.get(f"{side_prefix}_goalie_ga") or 0.0)
            if g_toi <= 1.0 and g_sa <= 0.0:
                continue
            shot_share = min(1.0, g_sa / max(team_sog_ag, g_sa, 1.0))
            exp_ga = opp_xg_all * shot_share
            game_gsax = exp_ga - g_ga
            gs = self.goalies[gkey]
            gs.starts_career += 1
            gs.starts_season += 1
            gs.toi_total += g_toi
            gs.shots_faced += g_sa
            gs.goals_allowed += g_ga
            gs.exp_goals_against += exp_ga
            gs.gsax_total += game_gsax
            gs.recent_gsax.append(game_gsax)
            gs.last_start_date = gdate
            team_state.goalie_starts_season[gkey] = team_state.goalie_starts_season.get(gkey, 0) + 1
