"""Anti-leakage, hockey-physics pricing, team/goalie normalization, and Kalshi ticker tests for NHL model."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from nhl_model.config import arena_distance_miles, normalize_nhl_team
from nhl_model.data.loader import normalize_goalie_key
from nhl_model.execution.kalshi import _parse_kalshi_event_teams
from nhl_model.features.ratings import NHLRatingsEngine
from nhl_model.models.pricing import (
    devig_two_way,
    ev_at_american_odds,
    evaluate_nhl_markets_from_lambdas,
    nhl_final_score_matrix,
)


def test_team_and_goalie_normalization() -> None:
    assert normalize_nhl_team("LA") == "LAK"
    assert normalize_nhl_team("L.A") == "LAK"
    assert normalize_nhl_team("NJ") == "NJD"
    assert normalize_nhl_team("T.B") == "TBL"
    assert normalize_nhl_team("SJ") == "SJS"
    assert normalize_nhl_team("ARI") == "UTA"
    assert normalize_nhl_team("Utah Hockey Club") == "UTA"
    assert normalize_nhl_team("Montréal Canadiens") == "MTL"
    assert normalize_nhl_team("St. Louis Blues") == "STL"

    # Goalie key matches both SDV ("J. Swayman") and DailyFaceoff ("Jeremy Swayman")
    assert normalize_goalie_key("J. Swayman") == normalize_goalie_key("Jeremy Swayman") == "j_swayman"
    assert normalize_goalie_key("U. Luukkonen") == normalize_goalie_key("Ukko-Pekka Luukkonen") == "u_luukkonen"

    assert arena_distance_miles("BOS", "LAK") > 2500.0
    assert arena_distance_miles("NYR", "NYR") == 0.0


def test_hockey_physics_score_matrix_invariants() -> None:
    mat = nhl_final_score_matrix(3.1, 2.7, en_prob_1goal=0.33)
    # Valid PMF
    assert mat.sum() == pytest.approx(1.0, abs=1e-9)
    assert np.all(mat >= 0.0)
    # Zero ties in final NHL score matrix (OT/SO guarantees a winner!)
    assert np.trace(mat) == pytest.approx(0.0, abs=1e-12)

    ev60 = evaluate_nhl_markets_from_lambdas(3.1, 2.7, home_spread=-1.5, total_line=6.0, en_prob_1goal=0.33)
    ev65 = evaluate_nhl_markets_from_lambdas(3.1, 2.7, home_spread=-1.5, total_line=6.5, en_prob_1goal=0.33)
    # Integer total 6.0 must have positive push probability; half-goal 6.5 must have 0 push!
    assert ev60["p_total_push"] > 0.10
    assert ev65["p_total_push"] == pytest.approx(0.0, abs=1e-12)
    assert ev60["p_over"] + ev60["p_under"] + ev60["p_total_push"] == pytest.approx(1.0, abs=1e-4)

    # Higher empty-net rate increases -1.5 favorite covers, expected total, and Over 5.5 / 6.5 probability!
    ev_low_en = evaluate_nhl_markets_from_lambdas(3.1, 2.7, home_spread=-1.5, total_line=5.5, en_prob_1goal=0.10)
    ev_hi_en = evaluate_nhl_markets_from_lambdas(3.1, 2.7, home_spread=-1.5, total_line=5.5, en_prob_1goal=0.45)
    assert ev_hi_en["p_home_m15"] > ev_low_en["p_home_m15"]
    assert ev_hi_en["exp_total"] > ev_low_en["exp_total"]
    assert ev_hi_en["p_over"] > ev_low_en["p_over"]

    # Power de-vig & exact push-aware EV
    pa, pb = devig_two_way(+164, -198)
    assert pa is not None and pb is not None
    assert pa + pb == pytest.approx(1.0, abs=1e-6)
    assert 0.35 < pa < 0.40
    # Push reduces loss probability cleanly
    assert ev_at_american_odds(0.48, -110, prob_push=0.14) > ev_at_american_odds(0.48, -110, prob_push=0.0)


def test_kalshi_event_ticker_parser_handles_2letter_and_3letter_teams() -> None:
    assert _parse_kalshi_event_teams("KXNHLSPREAD-26DEC17CGYTB") == ("2026-12-17", "CGY", "TBL")
    assert _parse_kalshi_event_teams("KXNHLSPREAD-26DEC17TORNJ") == ("2026-12-17", "TOR", "NJD")
    assert _parse_kalshi_event_teams("KXNHLSPREAD-26DEC19LACBJ") == ("2026-12-19", "LAK", "CBJ")
    assert _parse_kalshi_event_teams("KXNHLSPREAD-26DEC19SJVAN") == ("2026-12-19", "SJS", "VAN")
    assert _parse_kalshi_event_teams("KXNHLTOTAL-26DEC20OTTCHI") == ("2026-12-20", "OTT", "CHI")


def test_ratings_engine_strict_zero_leakage() -> None:
    """Mutating a future game's score or boxscore MUST NOT change any feature snapshotted before it."""
    g1 = {
        "season": 2026,
        "game_date": pd.Timestamp("2025-11-01"),
        "home_team": "BOS",
        "away_team": "TOR",
        "home_score": 4.0,
        "away_score": 2.0,
        "went_to_ot": 0.0,
        "h_xgf_5v5": 2.8,
        "a_xgf_5v5": 2.1,
        "h_xgf_all": 3.4,
        "a_xgf_all": 2.5,
        "home_goalie_key": "j_swayman",
        "home_goalie_toi": 60.0,
        "home_goalie_sa": 28.0,
        "home_goalie_ga": 2.0,
        "away_goalie_key": "j_woll",
        "away_goalie_toi": 59.0,
        "away_goalie_sa": 30.0,
        "away_goalie_ga": 4.0,
    }
    g2_a = {**g1, "game_date": pd.Timestamp("2025-11-03"), "home_score": 1.0, "away_score": 0.0}
    g2_b = {**g1, "game_date": pd.Timestamp("2025-11-03"), "home_score": 9.0, "away_score": 8.0}

    eng_a = NHLRatingsEngine()
    eng_b = NHLRatingsEngine()
    eng_a.update_with_game(g1)
    eng_b.update_with_game(g1)

    snap_a = eng_a.snapshot_game_features(
        season=2026, game_date=pd.Timestamp("2025-11-03"), home_team="BOS", away_team="TOR",
        home_goalie_key="j_swayman", away_goalie_key="j_woll",
    )
    snap_b = eng_b.snapshot_game_features(
        season=2026, game_date=pd.Timestamp("2025-11-03"), home_team="BOS", away_team="TOR",
        home_goalie_key="j_swayman", away_goalie_key="j_woll",
    )
    eng_a.update_with_game(g2_a)
    eng_b.update_with_game(g2_b)

    # Identical pre-game snapshots despite wildly different outcomes in game 2
    assert snap_a == snap_b
    # And after updating, game 3 snapshots DO diverge
    snap3_a = eng_a.snapshot_game_features(season=2026, game_date=pd.Timestamp("2025-11-05"), home_team="BOS", away_team="TOR")
    snap3_b = eng_b.snapshot_game_features(season=2026, game_date=pd.Timestamp("2025-11-05"), home_team="BOS", away_team="TOR")
    assert snap3_a["h_off_goals"] < snap3_b["h_off_goals"]
    # And back-to-back / rest calculation is exact (Nov 1 -> Nov 3 = 1 day rest; Nov 3 -> Nov 4 = B2B!)
    assert snap_a["h_rest_days"] == 1.0
    assert snap_a["h_is_b2b"] == 0.0
    snap_b2b = eng_a.snapshot_game_features(season=2026, game_date=pd.Timestamp("2025-11-04"), home_team="BOS", away_team="TOR")
    assert snap_b2b["h_is_b2b"] == 1.0
    assert snap_b2b["a_is_road_b2b"] == 1.0


def test_operationalized_vig_cleared_ev_gate() -> None:
    from nhl_model.predict import _classify_nhl_tier

    # 1. Loose Exchange EV 3.4% that fails vigged BookEV >= 3.0% is demoted to LEAN
    tier_loose, _ = _classify_nhl_tier(
        best_ev_pct=3.4, book_ev_pct=0.6, orig_agrees=True,
        prob_edge_pct=2.8, orig_prob_edge_pct=1.2, min_gp=20.0, goalies_confirmed=True,
    )
    assert tier_loose == "LEAN"

    # 2. Longshot puck-line flicker (ExchEV 5.5%, BookEV 3.1%, but prob_edge only 1.8% < 2.5%) is blocked
    tier_flicker, _ = _classify_nhl_tier(
        best_ev_pct=5.5, book_ev_pct=3.1, orig_agrees=True,
        prob_edge_pct=1.8, orig_prob_edge_pct=1.0, min_gp=20.0, goalies_confirmed=True,
    )
    assert tier_flicker == "LEAN"

    # 3. Stale/broken quote (> 20% EV sanity cap) is blocked
    tier_stale, _ = _classify_nhl_tier(
        best_ev_pct=24.0, book_ev_pct=6.0, orig_agrees=True,
        prob_edge_pct=8.0, orig_prob_edge_pct=5.0, min_gp=20.0, goalies_confirmed=True,
    )
    assert tier_stale == "PASS"

    # 4. Vig-cleared BookEV >= 3.0% + ExchEV >= 5.0% + ProbEdge >= 2.5% + confirmed goalies -> PLAY / STRONG
    tier_play, _ = _classify_nhl_tier(
        best_ev_pct=6.2, book_ev_pct=3.3, orig_agrees=True,
        prob_edge_pct=3.1, orig_prob_edge_pct=2.4, min_gp=20.0, goalies_confirmed=True,
    )
    assert tier_play == "PLAY"

    tier_strong, _ = _classify_nhl_tier(
        best_ev_pct=8.1, book_ev_pct=4.5, orig_agrees=True,
        prob_edge_pct=4.0, orig_prob_edge_pct=3.2, min_gp=20.0, goalies_confirmed=True,
    )
    assert tier_strong == "STRONG"

    # 5. Same edge without confirmed goalies -> WAIT_GOALIE
    tier_wait, _ = _classify_nhl_tier(
        best_ev_pct=6.8, book_ev_pct=3.5, orig_agrees=True,
        prob_edge_pct=3.3, orig_prob_edge_pct=2.5, min_gp=20.0, goalies_confirmed=False,
    )
    assert tier_wait == "WAIT_GOALIE"

