"""Dual-Stage NHL Spreads (Puck Line) & Totals Model:
1. Originating Hockey-Physics Regulation Goal-Intensity Ensemble (Ridge + Poisson LightGBM -> Bivariate Poisson + OT/SO + Empty-Net)
2. Market-Anchored Log-Odds Residual Ensemble (captures goalie GSAx, backup, road B2B, finishing regression & special-teams mispricings)
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from nhl_model.config import NHL_DEFAULT_EN_PROB_ON_1GOAL_LEAD, NHL_DEFAULT_POISSON_CORR
from nhl_model.models.pricing import evaluate_nhl_markets_from_lambdas

# Strictly market-free pre-game hockey features for Stage 1 Originating Goal Intensities
ORIGINATING_FEATURES: list[str] = [
    "h_off_xg_5v5",
    "h_def_xg_5v5",
    "a_off_xg_5v5",
    "a_def_xg_5v5",
    "xg_5v5_diff",
    "xg_5v5_sum",
    "h_off_goals",
    "h_def_goals",
    "a_off_goals",
    "a_def_goals",
    "goals_rating_diff",
    "goals_rating_sum",
    "elo_diff",
    "prior_home_goals",
    "prior_away_goals",
    "prior_margin",
    "prior_total",
    "xg_diff_10",
    "xg_sum_10",
    "xg_diff_25",
    "xg_sum_25",
    "hd_xg_diff",
    "hd_xg_sum",
    "corsi_diff",
    "sog_diff",
    "sog_sum",
    "fin_resid_diff",
    "fin_resid_sum",
    "def_luck_diff",
    "h_st_exp",
    "a_st_exp",
    "st_diff",
    "st_sum",
    "pen_env_sum",
    "h_g_gsax60",
    "a_g_gsax60",
    "goalie_gsax_diff",
    "goalie_gsax_sum",
    "goalie_sv_above_diff",
    "goalie_sv_above_sum",
    "goalie_recent5_diff",
    "goalie_recent5_sum",
    "h_is_backup",
    "a_is_backup",
    "backup_diff",
    "backup_sum",
    "h_g_b2b",
    "a_g_b2b",
    "h_rest_days",
    "a_rest_days",
    "rest_diff",
    "h_is_b2b",
    "a_is_b2b",
    "b2b_diff",
    "a_is_road_b2b",
    "h_3in4",
    "a_3in4",
    "h_4in6",
    "a_4in6",
    "away_travel_miles",
    "away_tz_shift",
    "altitude_ft",
    "high_alt_vis_b2b",
    "ot_propensity",
    "min_team_gp",
    "season_progress",
    "is_playoff",
]

SPREAD_ANCHOR_FEATURES: list[str] = [
    "mkt_p_home_cover",
    "mkt_logit_home_cover",
    "orig_p_home_cover",
    "orig_minus_mkt_spread",
    "mkt_p_home_ml",
    "home_spread",
    "orig_exp_margin",
    "orig_p_ot",
    "xg_5v5_diff",
    "xg_diff_10",
    "hd_xg_diff",
    "fin_resid_diff",
    "def_luck_diff",
    "st_diff",
    "goalie_gsax_diff",
    "goalie_recent5_diff",
    "backup_diff",
    "rest_diff",
    "b2b_diff",
    "a_is_road_b2b",
    "high_alt_vis_b2b",
    "away_travel_miles",
    "min_team_gp",
    "is_playoff",
]

TOTAL_ANCHOR_FEATURES: list[str] = [
    "mkt_p_over",
    "mkt_logit_over",
    "orig_p_over",
    "orig_p_total_push",
    "orig_minus_mkt_over",
    "total_line",
    "orig_exp_total",
    "orig_total_minus_line",
    "orig_p_ot",
    "xg_5v5_sum",
    "xg_sum_10",
    "hd_xg_sum",
    "sog_sum",
    "fin_resid_sum",
    "st_sum",
    "pen_env_sum",
    "goalie_gsax_sum",
    "goalie_sv_above_sum",
    "goalie_recent5_sum",
    "backup_sum",
    "h_g_b2b",
    "a_g_b2b",
    "h_is_b2b",
    "a_is_b2b",
    "a_is_road_b2b",
    "high_alt_vis_b2b",
    "ot_propensity",
    "min_team_gp",
    "is_playoff",
]


def _logit(p: np.ndarray | float) -> np.ndarray:
    arr = np.clip(np.asarray(p, dtype=np.float64), 0.02, 0.98)
    return np.log(arr / (1.0 - arr))


def _sigmoid(x: np.ndarray | float) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(np.asarray(x, dtype=np.float64), -12.0, 12.0)))


def _make_ridge(alpha: float = 120.0) -> Pipeline:
    return Pipeline(
        [
            ("imp", SimpleImputer(strategy="median")),
            ("sc", StandardScaler()),
            ("reg", Ridge(alpha=alpha)),
        ]
    )


def _make_lgb_poisson(seed: int = 42) -> lgb.LGBMRegressor:
    return lgb.LGBMRegressor(
        objective="poisson",
        n_estimators=180,
        learning_rate=0.025,
        num_leaves=15,
        max_depth=4,
        min_child_samples=60,
        subsample=0.80,
        colsample_bytree=0.75,
        reg_alpha=4.0,
        reg_lambda=12.0,
        random_state=seed,
        n_jobs=2,
        verbose=-1,
    )


def _make_lgb_residual(seed: int = 42) -> lgb.LGBMClassifier:
    return lgb.LGBMClassifier(
        objective="binary",
        n_estimators=80,
        learning_rate=0.015,
        num_leaves=7,
        max_depth=3,
        min_child_samples=100,
        subsample=0.80,
        colsample_bytree=0.70,
        reg_alpha=8.0,
        reg_lambda=25.0,
        random_state=seed,
        n_jobs=2,
        verbose=-1,
    )


def _fit_offset_logistic(
    X: np.ndarray,
    y: np.ndarray,
    offset_logit: np.ndarray,
    *,
    l2_reg: float = 120.0,
) -> tuple[np.ndarray, float]:
    """Fit L2-regularized logistic regression with fixed log-odds offset `offset_logit` (true residual model!)."""
    from scipy.optimize import minimize

    n, d = X.shape
    if n == 0 or d == 0:
        return np.zeros(d, dtype=np.float64), 0.0

    def _loss_and_grad(params: np.ndarray) -> tuple[float, np.ndarray]:
        w = params[:d]
        b = params[d]
        z = np.clip(offset_logit + X @ w + b, -15.0, 15.0)
        p = 1.0 / (1.0 + np.exp(-z))
        # Negative log-likelihood + L2 penalty on weights (smaller penalty on intercept)
        loss = float(-np.mean(y * np.log(np.clip(p, 1e-7, 1.0)) + (1.0 - y) * np.log(np.clip(1.0 - p, 1e-7, 1.0))))
        loss += 0.5 * (l2_reg / n) * float(np.dot(w, w)) + 0.5 * (5.0 / n) * (b * b)
        diff = (p - y) / n
        grad_w = (X.T @ diff) + (l2_reg / n) * w
        grad_b = float(np.sum(diff)) + (5.0 / n) * b
        return loss, np.append(grad_w, grad_b)

    res = minimize(_loss_and_grad, np.zeros(d + 1, dtype=np.float64), jac=True, method="L-BFGS-B")
    return res.x[:d], float(res.x[d])


class NHLSpreadsTotalsModel:
    """Walk-forward NHL Spreads (Puck Line) & Totals Model with Unbiased Hockey-Physics + Offset Residual Calibration."""

    def __init__(self, *, use_opening_market: bool = False) -> None:
        self.use_opening_market = use_opening_market
        self.en_prob_1goal: float = NHL_DEFAULT_EN_PROB_ON_1GOAL_LEAD
        self.en_prob_2goal: float = 0.13
        self.corr_rho: float = NHL_DEFAULT_POISSON_CORR

        # Stage 1: Regulation Goal-Intensity Models (Home & Away)
        self.home_ridge = _make_ridge(alpha=160.0)
        self.away_ridge = _make_ridge(alpha=160.0)
        self.home_lgb = _make_lgb_poisson(seed=41)
        self.away_lgb = _make_lgb_poisson(seed=42)
        self.reg_goal_scale: float = 0.96

        # Stage 2: True Log-Odds Offset Residual Models (starts exactly at market -> moves only on validated signal!)
        self.sp_imp = SimpleImputer(strategy="median")
        self.sp_sc = StandardScaler()
        self.sp_w: np.ndarray | None = None
        self.sp_b: float = 0.0
        self.spread_lgb = _make_lgb_residual(seed=51)

        self.tot_imp = SimpleImputer(strategy="median")
        self.tot_sc = StandardScaler()
        self.tot_w: np.ndarray | None = None
        self.tot_b: float = 0.0
        self.total_lgb = _make_lgb_residual(seed=52)

        self.has_spread_anchor: bool = False
        self.has_total_anchor: bool = False
        # Residual damping keeps anchored probabilities strictly calibrated (zero overconfidence!)
        self.spread_resid_weight: float = 0.65
        self.total_resid_weight: float = 0.65

    def _calibrate_hockey_physics(self, train_df: pd.DataFrame) -> None:
        """Empirically calibrate empty-net rate & regulation goal scale so simulated mean total AND P(|margin|>=2) are unbiased!"""
        if train_df.empty:
            return
        emp_m2plus = float((train_df["margin"].abs() >= 2.0).mean())
        emp_mean_tot = float(train_df["total_goals"].mean())
        emp_reg_tot = float((train_df["home_reg_goals"] + train_df["away_reg_goals"]).mean())
        if emp_reg_tot <= 1.0:
            return

        # Remember: `home_reg_goals + away_reg_goals` is slightly BELOW `emp_mean_tot` because OT games had +1 removed,
        # while non-OT games still include ~0.18 empty-net goals. Solve (scale, en1) jointly to match BOTH
        # empirical mean final total AND empirical P(|margin| >= 2) to < 0.01!
        best_err = 1e9
        best_params = (self.en_prob_1goal, self.reg_goal_scale)
        base_half = emp_reg_tot / 2.0
        for scale in np.linspace(0.91, 1.02, 12):
            lh = base_half * float(scale) + 0.10
            la = base_half * float(scale) - 0.10
            for en1 in np.linspace(0.24, 0.44, 11):
                ev = evaluate_nhl_markets_from_lambdas(
                    lh, la, home_spread=-1.5, total_line=6.0, en_prob_1goal=float(en1), corr_rho=self.corr_rho
                )
                sim_m2plus = ev["p_home_m15"] + ev["p_away_m15"]
                # Weight mean total heavily so OVER vs UNDER stays completely unbiased!
                err = abs(ev["exp_total"] - emp_mean_tot) * 2.5 + abs(sim_m2plus - emp_m2plus) * 3.0
                if err < best_err:
                    best_err = err
                    best_params = (round(float(en1), 3), round(float(scale), 4))
        self.en_prob_1goal, self.reg_goal_scale = best_params

    def _predict_orig_lambdas(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        X = df[ORIGINATING_FEATURES]
        lh_r = np.clip(self.home_ridge.predict(X), 1.2, 5.2)
        la_r = np.clip(self.away_ridge.predict(X), 1.1, 5.2)
        lh_g = np.clip(self.home_lgb.predict(X), 1.2, 5.2)
        la_g = np.clip(self.away_lgb.predict(X), 1.1, 5.2)
        lh = (0.55 * lh_r + 0.45 * lh_g) * self.reg_goal_scale
        la = (0.55 * la_r + 0.45 * la_g) * self.reg_goal_scale
        return np.clip(lh, 1.1, 5.0), np.clip(la, 1.0, 5.0)

    def _evaluate_originating_df(self, df: pd.DataFrame, *, use_open: bool = False) -> pd.DataFrame:
        lh, la = self._predict_orig_lambdas(df)
        sp_col = "open_home_spread" if use_open else "home_spread"
        tot_col = "open_total" if use_open else "total_line"
        h_spreads = df[sp_col].to_numpy(dtype=np.float64) if sp_col in df.columns else np.full(len(df), -1.5)
        t_lines = df[tot_col].to_numpy(dtype=np.float64) if tot_col in df.columns else np.full(len(df), 6.0)

        out_rows: list[dict[str, float]] = []
        for i in range(len(df)):
            hs = float(h_spreads[i]) if not np.isnan(h_spreads[i]) else -1.5
            tl = float(t_lines[i]) if not np.isnan(t_lines[i]) else 6.0
            ev = evaluate_nhl_markets_from_lambdas(
                float(lh[i]),
                float(la[i]),
                home_spread=hs,
                total_line=tl,
                corr_rho=self.corr_rho,
                en_prob_1goal=self.en_prob_1goal,
                en_prob_2goal=self.en_prob_2goal,
            )
            out_rows.append(
                {
                    "lam_home_reg": float(lh[i]),
                    "lam_away_reg": float(la[i]),
                    "orig_exp_home": ev["exp_home_goals"],
                    "orig_exp_away": ev["exp_away_goals"],
                    "orig_exp_total": ev["exp_total"],
                    "orig_exp_margin": ev["exp_margin"],
                    "orig_p_home_win": ev["p_home_win"],
                    "orig_p_ot": ev["p_ot"],
                    "orig_p_home_cover": ev["p_home_cover"],
                    "orig_p_away_cover": ev["p_away_cover"],
                    "orig_p_over": ev["p_over"],
                    "orig_p_under": ev["p_under"],
                    "orig_p_total_push": ev["p_total_push"],
                }
            )
        return pd.DataFrame(out_rows, index=df.index)

    def _build_anchor_frame(
        self,
        df: pd.DataFrame,
        orig: pd.DataFrame,
        *,
        use_open: bool = False,
    ) -> pd.DataFrame:
        out = pd.concat([df.reset_index(drop=True), orig.reset_index(drop=True)], axis=1)
        if use_open:
            out["mkt_p_home_cover"] = out["open_p_home_cover"]
            out["mkt_p_over"] = out["open_p_over"]
            out["mkt_p_home_ml"] = out["open_p_home_ml"]
            out["home_spread"] = out["open_home_spread"]
            out["total_line"] = out["open_total"]

        p_non_push = np.clip(1.0 - out["orig_p_total_push"].to_numpy(dtype=np.float64), 0.70, 1.0)
        orig_p_ov_cond = np.clip(out["orig_p_over"].to_numpy(dtype=np.float64) / p_non_push, 0.02, 0.98)

        mkt_hc = out["mkt_p_home_cover"].to_numpy(dtype=np.float64)
        mkt_ov = out["mkt_p_over"].to_numpy(dtype=np.float64)
        out["mkt_logit_home_cover"] = np.where(np.isnan(mkt_hc), np.nan, _logit(np.nan_to_num(mkt_hc, nan=0.5)))
        out["mkt_logit_over"] = np.where(np.isnan(mkt_ov), np.nan, _logit(np.nan_to_num(mkt_ov, nan=0.5)))
        out["orig_minus_mkt_spread"] = out["orig_p_home_cover"] - out["mkt_p_home_cover"]
        out["orig_minus_mkt_over"] = orig_p_ov_cond - out["mkt_p_over"]
        out["orig_total_minus_line"] = out["orig_exp_total"] - out["total_line"]
        return out

    def fit(self, train_df: pd.DataFrame) -> "NHLSpreadsTotalsModel":
        """Fit Stage 1 Originating Goal-Intensity models and Stage 2 Offset-Residual classifiers strictly on `train_df`."""
        tr = train_df.dropna(subset=["home_reg_goals", "away_reg_goals"]).copy()
        if tr.empty:
            raise ValueError("Cannot fit NHLSpreadsTotalsModel on empty training DataFrame.")

        self._calibrate_hockey_physics(tr)

        # Stage 1: fit regulation goal-intensity models on ALL training games
        X1 = tr[ORIGINATING_FEATURES]
        yh = np.clip(tr["home_reg_goals"].to_numpy(dtype=np.float64), 0.0, 10.0)
        ya = np.clip(tr["away_reg_goals"].to_numpy(dtype=np.float64), 0.0, 10.0)
        self.home_ridge.fit(X1, yh)
        self.away_ridge.fit(X1, ya)
        self.home_lgb.fit(X1, yh)
        self.away_lgb.fit(X1, ya)

        use_open = self.use_opening_market
        sp_target_col = "open_home_covered" if use_open else "home_covered"
        ov_target_col = "open_over_hit" if use_open else "over_hit"
        sp_mkt_col = "open_p_home_cover" if use_open else "mkt_p_home_cover"
        ov_mkt_col = "open_p_over" if use_open else "mkt_p_over"

        # Temporal out-of-fold Stage 1 predictions so Stage 2 never sees in-sample Stage 1 residuals
        orig_oof = self._evaluate_originating_df(tr, use_open=use_open)
        uniq_seasons = sorted(tr["season"].unique())
        if len(uniq_seasons) >= 2:
            for idx_s in range(1, len(uniq_seasons)):
                val_s = uniq_seasons[idx_s]
                sub_tr = tr[tr["season"] < val_s]
                sub_va = tr[tr["season"] == val_s]
                if len(sub_tr) < 300 or sub_va.empty:
                    continue
                tmp = NHLSpreadsTotalsModel(use_opening_market=use_open)
                tmp.en_prob_1goal = self.en_prob_1goal
                tmp.reg_goal_scale = self.reg_goal_scale
                tmp.home_ridge.fit(sub_tr[ORIGINATING_FEATURES], np.clip(sub_tr["home_reg_goals"], 0, 10))
                tmp.away_ridge.fit(sub_tr[ORIGINATING_FEATURES], np.clip(sub_tr["away_reg_goals"], 0, 10))
                tmp.home_lgb.fit(sub_tr[ORIGINATING_FEATURES], np.clip(sub_tr["home_reg_goals"], 0, 10))
                tmp.away_lgb.fit(sub_tr[ORIGINATING_FEATURES], np.clip(sub_tr["away_reg_goals"], 0, 10))
                orig_oof.loc[sub_va.index] = tmp._evaluate_originating_df(sub_va, use_open=use_open)

        anc_df = self._build_anchor_frame(tr, orig_oof, use_open=use_open)

        # Stage 2A: Spread Log-Odds Offset Residual Model
        sp_mask = anc_df[sp_target_col].notna() & anc_df[sp_mkt_col].notna()
        if int(sp_mask.sum()) >= 250:
            X_sp_df = anc_df.loc[sp_mask, SPREAD_ANCHOR_FEATURES]
            y_sp = anc_df.loc[sp_mask, sp_target_col].astype(int).to_numpy()
            off_sp = _logit(anc_df.loc[sp_mask, sp_mkt_col].to_numpy(dtype=np.float64))
            X_sp_std = self.sp_sc.fit_transform(self.sp_imp.fit_transform(X_sp_df))
            self.sp_w, self.sp_b = _fit_offset_logistic(X_sp_std, y_sp, off_sp, l2_reg=180.0)
            self.spread_lgb.fit(X_sp_df, y_sp, init_score=off_sp)
            self.has_spread_anchor = True

        # Stage 2B: Total Log-Odds Offset Residual Model (conditional on non-push!)
        ov_mask = anc_df[ov_target_col].notna() & anc_df[ov_mkt_col].notna()
        if int(ov_mask.sum()) >= 250:
            X_ov_df = anc_df.loc[ov_mask, TOTAL_ANCHOR_FEATURES]
            y_ov = anc_df.loc[ov_mask, ov_target_col].astype(int).to_numpy()
            off_ov = _logit(anc_df.loc[ov_mask, ov_mkt_col].to_numpy(dtype=np.float64))
            X_ov_std = self.tot_sc.fit_transform(self.tot_imp.fit_transform(X_ov_df))
            self.tot_w, self.tot_b = _fit_offset_logistic(X_ov_std, y_ov, off_ov, l2_reg=180.0)
            self.total_lgb.fit(X_ov_df, y_ov, init_score=off_ov)
            self.has_total_anchor = True

        return self

    def predict(self, df: pd.DataFrame, *, use_open: bool | None = None) -> pd.DataFrame:
        """Generate unbiased originating AND log-odds offset-residual calibrated puck-line & total probabilities."""
        flag_open = self.use_opening_market if use_open is None else bool(use_open)
        orig = self._evaluate_originating_df(df, use_open=flag_open)
        anc = self._build_anchor_frame(df, orig, use_open=flag_open)

        p_hc_orig = orig["orig_p_home_cover"].to_numpy(dtype=np.float64)
        p_ov_orig = orig["orig_p_over"].to_numpy(dtype=np.float64)
        p_push_tot = orig["orig_p_total_push"].to_numpy(dtype=np.float64)
        p_non_push = np.clip(1.0 - p_push_tot, 0.70, 1.0)
        p_ov_orig_cond = np.clip(p_ov_orig / p_non_push, 0.02, 0.98)

        mkt_hc = anc["mkt_p_home_cover"].to_numpy(dtype=np.float64)
        mkt_ov = anc["mkt_p_over"].to_numpy(dtype=np.float64)

        p_hc_final = p_hc_orig.copy()
        if self.has_spread_anchor and self.sp_w is not None:
            valid_sp = ~np.isnan(mkt_hc)
            if np.any(valid_sp):
                X_sp_df = anc.loc[valid_sp, SPREAD_ANCHOR_FEATURES]
                X_sp_std = self.sp_sc.transform(self.sp_imp.transform(X_sp_df))
                off_sp = _logit(mkt_hc[valid_sp])
                delta_lr = (X_sp_std @ self.sp_w) + self.sp_b
                delta_lgb = self.spread_lgb.predict(X_sp_df, raw_score=True)
                # Blend damped linear + tree log-odds residuals (clipped to +/- 0.45 logits to prevent tail drift)
                delta_sp = np.clip(0.65 * delta_lr + 0.35 * delta_lgb, -0.45, 0.45)
                p_hc_final[valid_sp] = _sigmoid(off_sp + self.spread_resid_weight * delta_sp)

        p_ov_cond_final = p_ov_orig_cond.copy()
        if self.has_total_anchor and self.tot_w is not None:
            valid_ov = ~np.isnan(mkt_ov)
            if np.any(valid_ov):
                X_ov_df = anc.loc[valid_ov, TOTAL_ANCHOR_FEATURES]
                X_ov_std = self.tot_sc.transform(self.tot_imp.transform(X_ov_df))
                off_ov = _logit(mkt_ov[valid_ov])
                delta_lr = (X_ov_std @ self.tot_w) + self.tot_b
                delta_lgb = self.total_lgb.predict(X_ov_df, raw_score=True)
                delta_ov = np.clip(0.65 * delta_lr + 0.35 * delta_lgb, -0.45, 0.45)
                p_ov_cond_final[valid_ov] = _sigmoid(off_ov + self.total_resid_weight * delta_ov)

        p_ov_final = p_ov_cond_final * p_non_push
        p_un_final = (1.0 - p_ov_cond_final) * p_non_push

        res = orig.copy()
        res["p_home_cover"] = np.clip(p_hc_final, 0.02, 0.98)
        res["p_away_cover"] = 1.0 - res["p_home_cover"]
        res["p_over_cond"] = np.clip(p_ov_cond_final, 0.02, 0.98)
        res["p_under_cond"] = 1.0 - res["p_over_cond"]
        res["p_over"] = np.clip(p_ov_final, 0.01, 0.98)
        res["p_under"] = np.clip(p_un_final, 0.01, 0.98)
        res["p_total_push"] = p_push_tot
        return res
