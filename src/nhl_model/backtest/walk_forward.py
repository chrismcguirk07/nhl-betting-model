"""Strict Walk-Forward Backtester for NHL Spreads (Puck Line) & Totals.

Enforces zero temporal leakage:
- For every test season `S` in `(2024, 2025, 2026, 2027)`, models train strictly on `season < S`
  (plus optional expanding within-season chronological blocks strictly satisfying `train_date < test_date`).
- Reports EVERY mandatory evaluation metric:
  1. Sample size (games & bets across seasons)
  2. Accuracy (MAE / RMSE for total goals & margin)
  3. Calibration (Brier score & Log-Loss vs. de-vigged sportsbook market)
  4. Exact vig-adjusted ROI using real historical American puck-line & total odds
  5. Zero-vig / 3%-fee exchange ROI
  6. Opening-to-Closing Line Value (CLV in probability pts) strictly keeping opening vs. closing lines separate!
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

from nhl_model.config import ARTIFACTS_DIR, DEFAULT_SEASONS, ODDS_SEASONS
from nhl_model.features.dataset import build_modeling_dataset
from nhl_model.models.pricing import american_to_decimal, american_to_implied, ev_at_american_odds
from nhl_model.models.spreads_totals import NHLSpreadsTotalsModel


def _brier(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean((y - p) ** 2)) if len(y) > 0 else float("nan")


def _logloss(y: np.ndarray, p: np.ndarray) -> float:
    if len(y) == 0:
        return float("nan")
    pc = np.clip(p, 1e-6, 1.0 - 1e-6)
    return float(-np.mean(y * np.log(pc) + (1.0 - y) * np.log(1.0 - pc)))


def _eval_bet_slice(bets_df: pd.DataFrame, *, label: str = "all") -> dict[str, Any]:
    if bets_df.empty:
        return {
            "label": label,
            "n_bets": 0,
            "wins": 0,
            "losses": 0,
            "pushes": 0,
            "win_pct": 0.0,
            "roi_book_pct": 0.0,
            "roi_exch_3pct": 0.0,
            "roi_zero_vig_pct": 0.0,
            "avg_ev_pct": 0.0,
            "avg_clv_prob_pct": None,
        }
    wins = int((bets_df["outcome"] == 1).sum())
    losses = int((bets_df["outcome"] == 0).sum())
    pushes = int((bets_df["outcome"] == -1).sum())
    decided = wins + losses
    pnl_book = float(bets_df["pnl_book"].sum())
    pnl_exch3 = float(bets_df["pnl_exch3"].sum())
    pnl_0vig = float(bets_df["pnl_0vig"].sum())
    staked = float(decided) if decided > 0 else 1.0
    clv_valid = bets_df["clv_prob"].dropna()
    return {
        "label": label,
        "n_bets": int(len(bets_df)),
        "wins": wins,
        "losses": losses,
        "pushes": pushes,
        "win_pct": round((wins / decided) * 100.0, 2) if decided > 0 else 0.0,
        "roi_book_pct": round((pnl_book / staked) * 100.0, 2) if decided > 0 else 0.0,
        "roi_exch_3pct": round((pnl_exch3 / staked) * 100.0, 2) if decided > 0 else 0.0,
        "roi_zero_vig_pct": round((pnl_0vig / staked) * 100.0, 2) if decided > 0 else 0.0,
        "avg_ev_pct": round(float(bets_df["ev"].mean()) * 100.0, 2),
        "avg_clv_prob_pct": round(float(clv_valid.mean()) * 100.0, 2) if len(clv_valid) > 0 else None,
    }


def _simulate_market_bets(
    oof: pd.DataFrame,
    *,
    market: str,
    prob_mode: str = "anchored",  # "anchored" | "originating" | "aligned"
    use_open_odds: bool = False,
    min_ev: float = 0.02,
    min_gp: float = 5.0,
) -> pd.DataFrame:
    """Simulate flat $1 bets on the higher-EV side of each game's puck line or total."""
    records: list[dict[str, Any]] = []
    for r in oof.itertuples(index=False):
        if float(getattr(r, "min_team_gp", 0.0)) < min_gp:
            continue

        if market == "spread":
            sp = getattr(r, "open_home_spread" if use_open_odds else "home_spread")
            h_odds = getattr(r, "open_home_spread_odds" if use_open_odds else "home_spread_odds")
            a_odds = getattr(r, "open_away_spread_odds" if use_open_odds else "away_spread_odds")
            close_p_h = getattr(r, "mkt_p_home_cover")
            close_p_a = getattr(r, "mkt_p_away_cover")
            open_p_h = getattr(r, "open_p_home_cover")
            open_p_a = getattr(r, "open_p_away_cover")
            if pd.isna(sp) or pd.isna(h_odds) or pd.isna(a_odds):
                continue
            p_h_anc = float(getattr(r, "p_home_cover"))
            p_h_ori = float(getattr(r, "orig_p_home_cover"))
            p_h = p_h_ori if prob_mode == "originating" else p_h_anc
            p_a = 1.0 - p_h
            p_push = 0.0
            ev_h = ev_at_american_odds(p_h, float(h_odds))
            ev_a = ev_at_american_odds(p_a, float(a_odds))
            pick_home = ev_h >= ev_a
            ev = ev_h if pick_home else ev_a
            if ev < min_ev:
                continue
            if prob_mode == "aligned":
                # Require originating hockey-physics model to agree with anchored direction!
                ev_ori_same = ev_at_american_odds(p_h_ori if pick_home else (1.0 - p_h_ori), float(h_odds if pick_home else a_odds))
                if ev_ori_same <= 0.0:
                    continue
            odds = float(h_odds if pick_home else a_odds)
            p_pick = p_h if pick_home else p_a
            devig_mkt_p = float((open_p_h if use_open_odds else close_p_h) if pick_home else (open_p_a if use_open_odds else close_p_a))
            close_mkt_p = float(close_p_h if pick_home else close_p_a) if pd.notna(close_p_h) else np.nan
            clv_prob = (close_mkt_p - devig_mkt_p) if (use_open_odds and pd.notna(close_mkt_p) and pd.notna(devig_mkt_p)) else np.nan

            margin = float(getattr(r, "margin"))
            pick_spread = float(sp) if pick_home else -float(sp)
            diff = (margin + float(sp)) if pick_home else (-margin - float(sp))
            outcome = 1 if diff > 1e-9 else (0 if diff < -1e-9 else -1)
            bucket = (
                "HOME_FAV_-1.5" if (pick_home and pick_spread < 0)
                else ("HOME_DOG_+1.5" if (pick_home and pick_spread > 0)
                else ("AWAY_FAV_-1.5" if (not pick_home and pick_spread < 0) else "AWAY_DOG_+1.5"))
            )
        else:
            tl = getattr(r, "open_total" if use_open_odds else "total_line")
            ov_odds = getattr(r, "open_over_odds" if use_open_odds else "over_odds")
            un_odds = getattr(r, "open_under_odds" if use_open_odds else "under_odds")
            close_p_ov = getattr(r, "mkt_p_over")
            close_p_un = getattr(r, "mkt_p_under")
            open_p_ov = getattr(r, "open_p_over")
            open_p_un = getattr(r, "open_p_under")
            if pd.isna(tl) or pd.isna(ov_odds) or pd.isna(un_odds):
                continue
            p_push = float(getattr(r, "p_total_push"))
            p_ov_anc = float(getattr(r, "p_over"))
            p_un_anc = float(getattr(r, "p_under"))
            p_ov_ori = float(getattr(r, "orig_p_over"))
            p_un_ori = float(getattr(r, "orig_p_under"))
            p_ov = p_ov_ori if prob_mode == "originating" else p_ov_anc
            p_un = p_un_ori if prob_mode == "originating" else p_un_anc
            ev_ov = ev_at_american_odds(p_ov, float(ov_odds), prob_push=p_push)
            ev_un = ev_at_american_odds(p_un, float(un_odds), prob_push=p_push)
            pick_over = ev_ov >= ev_un
            ev = ev_ov if pick_over else ev_un
            if ev < min_ev:
                continue
            if prob_mode == "aligned":
                ev_ori_same = ev_at_american_odds(
                    p_ov_ori if pick_over else p_un_ori,
                    float(ov_odds if pick_over else un_odds),
                    prob_push=p_push,
                )
                if ev_ori_same <= 0.0:
                    continue
            odds = float(ov_odds if pick_over else un_odds)
            p_pick = p_ov if pick_over else p_un
            devig_mkt_p = float((open_p_ov if use_open_odds else close_p_ov) if pick_over else (open_p_un if use_open_odds else close_p_un))
            close_mkt_p = float(close_p_ov if pick_over else close_p_un) if pd.notna(close_p_ov) else np.nan
            # Only compute probability CLV when total line stayed same (or note total move in goals!)
            same_line = pd.notna(getattr(r, "total_line")) and abs(float(getattr(r, "total_line")) - float(tl)) < 0.01
            clv_prob = (
                (close_mkt_p - devig_mkt_p)
                if (use_open_odds and same_line and pd.notna(close_mkt_p) and pd.notna(devig_mkt_p))
                else np.nan
            )

            tot_g = float(getattr(r, "total_goals"))
            diff = (tot_g - float(tl)) if pick_over else (float(tl) - tot_g)
            outcome = 1 if diff > 1e-9 else (0 if diff < -1e-9 else -1)
            bucket = f"{'OVER' if pick_over else 'UNDER'}_{float(tl):.1f}"

        dec = american_to_decimal(odds)
        pnl_book = (dec - 1.0) if outcome == 1 else (-1.0 if outcome == 0 else 0.0)
        # Zero-vig fair payout at de-vigged market price + 3% Novig taker fee on profit
        fair_dec = (1.0 / max(devig_mkt_p, 0.02)) if pd.notna(devig_mkt_p) else dec
        pnl_0vig = (fair_dec - 1.0) if outcome == 1 else (-1.0 if outcome == 0 else 0.0)
        pnl_exch3 = ((fair_dec - 1.0) * 0.97) if outcome == 1 else (-1.0 if outcome == 0 else 0.0)

        records.append(
            {
                "game_id": int(getattr(r, "game_id")),
                "season": int(getattr(r, "season")),
                "game_date_str": str(getattr(r, "game_date_str")),
                "market": market,
                "bucket": bucket,
                "odds": odds,
                "p_pick": p_pick,
                "ev": ev,
                "clv_prob": clv_prob,
                "outcome": outcome,
                "pnl_book": pnl_book,
                "pnl_exch3": pnl_exch3,
                "pnl_0vig": pnl_0vig,
                "backup_sum": float(getattr(r, "backup_sum", 0.0)),
                "a_is_road_b2b": float(getattr(r, "a_is_road_b2b", 0.0)),
                "goalie_gsax_diff": abs(float(getattr(r, "goalie_gsax_diff", 0.0))),
            }
        )
    return pd.DataFrame(records)


def run_walk_forward_backtest(
    *,
    test_seasons: Iterable[int] = (2024, 2025, 2026, 2027),
    save_artifact: bool = True,
) -> dict[str, Any]:
    """Execute strict expanding-window walk-forward validation across 2024-2027 NHL seasons."""
    bundle = build_modeling_dataset(seasons=DEFAULT_SEASONS, odds_seasons=ODDS_SEASONS, refresh_current=False)
    df = bundle.df

    oof_close_frames: list[pd.DataFrame] = []
    oof_open_frames: list[pd.DataFrame] = []

    for yr in sorted(int(s) for s in test_seasons):
        tr = df[df["season"] < yr].copy()
        te = df[df["season"] == yr].copy()
        if len(tr) < 800 or te.empty:
            continue

        # 1. Closing/Current-line anchored model (trained strictly on season < yr)
        m_close = NHLSpreadsTotalsModel(use_opening_market=False).fit(tr)
        p_close = m_close.predict(te, use_open=False)
        oof_close_frames.append(pd.concat([te.reset_index(drop=True), p_close.reset_index(drop=True)], axis=1))

        # 2. Opening-line anchored model (STRICTLY uses open_* features only, evaluated against open odds & closing CLV!)
        m_open = NHLSpreadsTotalsModel(use_opening_market=True).fit(tr)
        p_open = m_open.predict(te, use_open=True)
        oof_open_frames.append(pd.concat([te.reset_index(drop=True), p_open.reset_index(drop=True)], axis=1))

        print(f"[nhl-bt] Season {yr}: train={len(tr):,} test={len(te):,} | en1={m_close.en_prob_1goal:.2f}", flush=True)

    oof_close = pd.concat(oof_close_frames, ignore_index=True)
    oof_open = pd.concat(oof_open_frames, ignore_index=True)

    # Accuracy & Calibration metrics (strictly OOF across all test seasons)
    sp_eval = oof_close.dropna(subset=["home_covered", "mkt_p_home_cover"])
    ov_eval = oof_close.dropna(subset=["over_hit", "mkt_p_over"])

    calibration = {
        "n_test_games": int(len(oof_close)),
        "seasons_tested": [int(s) for s in sorted(oof_close["season"].unique())],
        "n_spread_odds_games": int(len(sp_eval)),
        "n_total_odds_games": int(len(ov_eval)),
        "margin_mae": round(float(np.mean(np.abs(oof_close["margin"] - oof_close["orig_exp_margin"]))), 4),
        "margin_rmse": round(float(np.sqrt(np.mean((oof_close["margin"] - oof_close["orig_exp_margin"]) ** 2))), 4),
        "total_mae": round(float(np.mean(np.abs(oof_close["total_goals"] - oof_close["orig_exp_total"]))), 4),
        "total_rmse": round(float(np.sqrt(np.mean((oof_close["total_goals"] - oof_close["orig_exp_total"]) ** 2))), 4),
        "spread_brier_market": round(_brier(sp_eval["home_covered"].to_numpy(), sp_eval["mkt_p_home_cover"].to_numpy()), 5),
        "spread_brier_originating": round(_brier(sp_eval["home_covered"].to_numpy(), sp_eval["orig_p_home_cover"].to_numpy()), 5),
        "spread_brier_anchored": round(_brier(sp_eval["home_covered"].to_numpy(), sp_eval["p_home_cover"].to_numpy()), 5),
        "spread_logloss_market": round(_logloss(sp_eval["home_covered"].to_numpy(), sp_eval["mkt_p_home_cover"].to_numpy()), 5),
        "spread_logloss_anchored": round(_logloss(sp_eval["home_covered"].to_numpy(), sp_eval["p_home_cover"].to_numpy()), 5),
        "total_brier_market": round(_brier(ov_eval["over_hit"].to_numpy(), ov_eval["mkt_p_over"].to_numpy()), 5),
        "total_brier_originating": round(_brier(ov_eval["over_hit"].to_numpy(), (ov_eval["orig_p_over"] / np.clip(1.0 - ov_eval["orig_p_total_push"], 0.7, 1.0)).to_numpy()), 5),
        "total_brier_anchored": round(_brier(ov_eval["over_hit"].to_numpy(), ov_eval["p_over_cond"].to_numpy()), 5),
        "total_logloss_market": round(_logloss(ov_eval["over_hit"].to_numpy(), ov_eval["mkt_p_over"].to_numpy()), 5),
        "total_logloss_anchored": round(_logloss(ov_eval["over_hit"].to_numpy(), ov_eval["p_over_cond"].to_numpy()), 5),
    }

    # Evaluate across EV thresholds, prob modes, and opening vs closing odds
    sweeps: dict[str, Any] = {}
    for mkt in ("spread", "total"):
        mkt_out: dict[str, Any] = {}
        for mode in ("originating", "anchored", "aligned"):
            rows_mode = []
            for thr in (0.01, 0.02, 0.03, 0.04, 0.05):
                b_close = _simulate_market_bets(oof_close, market=mkt, prob_mode=mode, use_open_odds=False, min_ev=thr)
                b_open = _simulate_market_bets(oof_open, market=mkt, prob_mode=mode, use_open_odds=True, min_ev=thr)
                rows_mode.append(
                    {
                        "min_ev_pct": round(thr * 100.0, 1),
                        "vs_close": _eval_bet_slice(b_close, label=f"{mkt}_{mode}_close_{thr:.2f}"),
                        "vs_open_clv": _eval_bet_slice(b_open, label=f"{mkt}_{mode}_open_{thr:.2f}"),
                    }
                )
            mkt_out[mode] = rows_mode

        # Detailed bucket & season breakdown at 2.5% EV aligned (vs close & vs open)
        b_detail_open = _simulate_market_bets(oof_open, market=mkt, prob_mode="aligned", use_open_odds=True, min_ev=0.025)
        b_detail_close = _simulate_market_bets(oof_close, market=mkt, prob_mode="aligned", use_open_odds=False, min_ev=0.025)
        mkt_out["buckets_open_2_5pct"] = (
            [_eval_bet_slice(g, label=str(k)) for k, g in b_detail_open.groupby("bucket")]
            if not b_detail_open.empty
            else []
        )
        mkt_out["buckets_close_2_5pct"] = (
            [_eval_bet_slice(g, label=str(k)) for k, g in b_detail_close.groupby("bucket")]
            if not b_detail_close.empty
            else []
        )
        mkt_out["by_season_open_2_5pct"] = (
            [_eval_bet_slice(g, label=str(k)) for k, g in b_detail_open.groupby("season")]
            if not b_detail_open.empty
            else []
        )
        sweeps[mkt] = mkt_out

    summary = {
        "calibration": calibration,
        "sweeps": sweeps,
    }
    if save_artifact:
        out_p = ARTIFACTS_DIR / "backtest_summary.json"
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"[nhl-bt] Saved walk-forward audit -> {out_p}", flush=True)
    return summary
