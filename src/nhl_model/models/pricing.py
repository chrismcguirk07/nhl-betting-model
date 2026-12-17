"""Hockey-physics bivariate goal simulator (Regulation + Empty-Net + OT/SO) and exact de-vig/EV/Kelly pricing."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.optimize import brentq
from scipy.stats import poisson

from nhl_model.config import (
    DEFAULT_KELLY_FRACTION,
    DEFAULT_MAX_BET_PCT,
    NHL_DEFAULT_EN_PROB_ON_1GOAL_LEAD,
    NHL_DEFAULT_POISSON_CORR,
)


def american_to_decimal(odds: float | int) -> float:
    o = float(odds)
    if o >= 100.0:
        return 1.0 + o / 100.0
    if o <= -100.0:
        return 1.0 + 100.0 / abs(o)
    return 1.9090909


def american_to_implied(odds: float | int | None) -> float | None:
    if odds is None:
        return None
    try:
        o = float(odds)
    except Exception:
        return None
    if math.isnan(o) or abs(o) < 100.0:
        return None
    if o > 0:
        return 100.0 / (o + 100.0)
    return abs(o) / (abs(o) + 100.0)


def prob_to_american(prob: float) -> int:
    p = min(max(float(prob), 0.005), 0.995)
    if p >= 0.5:
        return int(round(-100.0 * p / (1.0 - p)))
    return int(round(100.0 * (1.0 - p) / p))


def devig_two_way(odds_a: float | int | None, odds_b: float | int | None) -> tuple[float | None, float | None]:
    """Power de-vig a two-way market (handles asymmetric NHL puck lines like +165 / -198 accurately)."""
    pa = american_to_implied(odds_a)
    pb = american_to_implied(odds_b)
    if pa is None or pb is None or pa <= 0 or pb <= 0:
        return None, None
    s = pa + pb
    if s <= 1.0 + 1e-6:
        return pa / s, pb / s
    # Power method: solve pa^k + pb^k = 1 for k > 1
    try:
        k = brentq(lambda x: (pa**x) + (pb**x) - 1.0, 1.0, 12.0, xtol=1e-7)
        qa = pa**k
        qb = pb**k
        tot = qa + qb
        return float(qa / tot), float(qb / tot)
    except Exception:
        return float(pa / s), float(pb / s)


def ev_at_american_odds(prob_win: float, odds: float | int, *, prob_push: float = 0.0) -> float:
    """Exact expected value per $1 staked (handles integer-total pushes cleanly)."""
    pw = min(max(float(prob_win), 0.0), 1.0)
    pp = min(max(float(prob_push), 0.0), max(0.0, 1.0 - pw))
    pl = max(0.0, 1.0 - pw - pp)
    dec = american_to_decimal(odds)
    return float(pw * (dec - 1.0) - pl)


def ev_at_exchange_price(
    prob_win: float,
    ask_price: float,
    *,
    prob_push: float = 0.0,
    fee_rate: float = 0.0,
    fee_mode: str = "kalshi",
) -> float:
    """Fee-adjusted net EV on Kalshi (`0.07 * p * (1-p)`) or Novig (`0.03 * min(p, 1-p)`)."""
    p = min(max(float(ask_price), 0.01), 0.99)
    pw = min(max(float(prob_win), 0.0), 1.0)
    pp = min(max(float(prob_push), 0.0), max(0.0, 1.0 - pw))
    pl = max(0.0, 1.0 - pw - pp)
    if fee_mode == "kalshi":
        fee = 0.07 * p * (1.0 - p)
    elif fee_mode == "novig":
        fee = fee_rate * min(p, 1.0 - p)
    else:
        fee = fee_rate * p
    cost = p + fee
    if cost <= 0:
        return -1.0
    # Push refunds stake `p` (fee sunk); win pays $1.00
    exp_ret = pw * 1.0 + pp * p
    return float((exp_ret - cost) / cost)


def fractional_kelly(
    prob_win: float,
    odds: float | int,
    *,
    prob_push: float = 0.0,
    fraction: float = DEFAULT_KELLY_FRACTION,
    max_pct: float = DEFAULT_MAX_BET_PCT,
) -> float:
    """Conservative fractional Kelly bankroll sizing (0.25x Kelly capped at 2.5%)."""
    pw = min(max(float(prob_win), 0.0), 1.0)
    pp = min(max(float(prob_push), 0.0), max(0.0, 1.0 - pw))
    pl = max(0.0, 1.0 - pw - pp)
    b = american_to_decimal(odds) - 1.0
    if b <= 0 or (pw + pl) <= 0:
        return 0.0
    # Conditional on non-push outcome
    pw_c = pw / (pw + pl)
    pl_c = pl / (pw + pl)
    f_star = (b * pw_c - pl_c) / b
    if f_star <= 0:
        return 0.0
    return float(min(max_pct, f_star * fraction))


def nhl_final_score_matrix(
    lam_home_reg: float,
    lam_away_reg: float,
    *,
    corr_rho: float = NHL_DEFAULT_POISSON_CORR,
    en_prob_1goal: float = NHL_DEFAULT_EN_PROB_ON_1GOAL_LEAD,
    en_prob_2goal: float = 0.13,
    en_prob_second: float | None = None,
    ot_home_win_share: float = 0.515,
    max_goals: int = 12,
) -> np.ndarray:
    """Exact discrete final NHL score distribution `P[H_final, A_final]` incorporating:

    1. Bivariate Poisson regulation scoring (captures shared game pace correlation `corr_rho`).
    2. NHL Overtime/Shootout rule: every regulation tie (`H_reg == A_reg`) awards +1 goal to the winner
       (so final margin is ALWAYS +/-1 in OT/SO -> `-1.5` never covers in OT/SO, `+1.5` always covers!).
    3. Empty-net goal dynamics: a 1-goal regulation lead triggers a goalie pull (`en_prob_1goal` ~32%
       chance of an EN goal widening margin to +/-2 AND adding +1 to the total; ~9% of EN conversions get a 2nd EN).
    """
    lh = max(0.6, float(lam_home_reg))
    la = max(0.6, float(lam_away_reg))
    # Shared pace component lambda_0 = rho * sqrt(lh * la), bounded below min(lh, la)
    l0 = max(0.0, min(0.45 * min(lh, la), float(corr_rho) * math.sqrt(lh * la)))
    lh_ind = max(0.2, lh - l0)
    la_ind = max(0.2, la - l0)

    ks = np.arange(max_goals + 1)
    ph_ind = poisson.pmf(ks, lh_ind)
    pa_ind = poisson.pmf(ks, la_ind)
    p0 = poisson.pmf(ks, l0) if l0 > 1e-6 else np.eye(1, max_goals + 1)[0]

    # Exact bivariate Poisson PMF P_reg[h, a] = sum_z P(Z=z) * P(X=h-z) * P(Y=a-z)
    p_reg = np.zeros((max_goals + 1, max_goals + 1), dtype=np.float64)
    for z in range(max_goals + 1):
        pz = p0[z]
        if pz < 1e-10:
            continue
        rem = max_goals + 1 - z
        p_reg[z:, z:] += pz * np.outer(ph_ind[:rem], pa_ind[:rem])
    p_reg /= max(p_reg.sum(), 1e-12)

    # Transform regulation (h, a) -> final official score (hf, af)
    sz = max_goals + 3
    p_fin = np.zeros((sz, sz), dtype=np.float64)

    # Slightly tilt OT win probability toward stronger regulation team
    strength_edge = (lh - la) / max(lh + la, 1.0)
    p_ot_h = min(max(ot_home_win_share + 0.12 * strength_edge, 0.35), 0.65)
    p_en1 = min(max(float(en_prob_1goal), 0.0), 0.65)
    p_en2 = min(max(float(en_prob_2goal), 0.0), 0.35)
    raw_en_dbl = (0.09 * p_en1) if en_prob_second is None else float(en_prob_second)
    p_en_dbl = min(max(raw_en_dbl, 0.0), max(0.0, 0.5 * p_en1))
    p_en1_single = max(0.0, p_en1 - p_en_dbl)
    p_no_en1 = max(0.0, 1.0 - p_en1)

    for h in range(max_goals + 1):
        for a in range(max_goals + 1):
            prob = p_reg[h, a]
            if prob < 1e-12:
                continue
            diff = h - a
            if diff == 0:
                # OT/SO: +1 goal to winner (never ties!)
                p_fin[h + 1, a] += prob * p_ot_h
                p_fin[h, a + 1] += prob * (1.0 - p_ot_h)
            elif diff == 1:
                p_fin[h, a] += prob * p_no_en1
                p_fin[h + 1, a] += prob * p_en1_single
                p_fin[h + 2, a] += prob * p_en_dbl
            elif diff == -1:
                p_fin[h, a] += prob * p_no_en1
                p_fin[h, a + 1] += prob * p_en1_single
                p_fin[h, a + 2] += prob * p_en_dbl
            elif diff == 2:
                p_fin[h, a] += prob * (1.0 - p_en2)
                p_fin[h + 1, a] += prob * p_en2
            elif diff == -2:
                p_fin[h, a] += prob * (1.0 - p_en2)
                p_fin[h, a + 1] += prob * p_en2
            else:
                p_fin[h, a] += prob

    p_fin /= max(p_fin.sum(), 1e-12)
    return p_fin


def evaluate_nhl_markets_from_lambdas(
    lam_home_reg: float,
    lam_away_reg: float,
    *,
    home_spread: float = -1.5,
    total_line: float = 6.0,
    corr_rho: float = NHL_DEFAULT_POISSON_CORR,
    en_prob_1goal: float = NHL_DEFAULT_EN_PROB_ON_1GOAL_LEAD,
    en_prob_2goal: float = 0.13,
) -> dict[str, float]:
    """Compute exact probabilities for puck-line spread, alt spreads, and over/under totals from regulation lambdas."""
    p_fin = nhl_final_score_matrix(
        lam_home_reg,
        lam_away_reg,
        corr_rho=corr_rho,
        en_prob_1goal=en_prob_1goal,
        en_prob_2goal=en_prob_2goal,
    )
    sz = p_fin.shape[0]
    h_idx = np.arange(sz)[:, None]
    a_idx = np.arange(sz)[None, :]
    margin = h_idx - a_idx
    tot = h_idx + a_idx

    exp_home = float((p_fin * h_idx).sum())
    exp_away = float((p_fin * a_idx).sum())
    p_home_win = float(p_fin[margin > 0].sum())

    # Spread evaluation (home_spread e.g. -1.5 -> home covers if margin + home_spread > 0)
    hs = float(home_spread)
    p_home_cov = float(p_fin[margin + hs > 1e-9].sum())
    p_spread_push = float(p_fin[np.abs(margin + hs) <= 1e-9].sum())
    p_away_cov = float(max(0.0, 1.0 - p_home_cov - p_spread_push))

    # Standard puck lines (-1.5 / +1.5 / -2.5 / +2.5)
    p_home_m15 = float(p_fin[margin >= 2].sum())
    p_away_m15 = float(p_fin[margin <= -2].sum())
    p_home_m25 = float(p_fin[margin >= 3].sum())
    p_away_m25 = float(p_fin[margin <= -3].sum())

    # Total evaluation (exact integer push handling on 5.0, 6.0, 7.0!)
    tl = float(total_line)
    p_over = float(p_fin[tot > tl + 1e-9].sum())
    p_total_push = float(p_fin[np.abs(tot - tl) <= 1e-9].sum())
    p_under = float(max(0.0, 1.0 - p_over - p_total_push))

    # Regulation tie / OT prob (computed from regulation diagonal before OT shift)
    # Approximate cleanly via final 1-goal share minus non-OT 1-goal share, or compute exact sum_h P(h,h)
    lh = max(0.6, float(lam_home_reg))
    la = max(0.6, float(lam_away_reg))
    ks = np.arange(12)
    p_ot = float(np.sum(poisson.pmf(ks, lh) * poisson.pmf(ks, la)))

    return {
        "exp_home_goals": round(exp_home, 4),
        "exp_away_goals": round(exp_away, 4),
        "exp_total": round(exp_home + exp_away, 4),
        "exp_margin": round(exp_home - exp_away, 4),
        "p_home_win": round(p_home_win, 5),
        "p_ot": round(p_ot, 5),
        "p_home_cover": round(p_home_cov, 5),
        "p_away_cover": round(p_away_cov, 5),
        "p_spread_push": round(p_spread_push, 5),
        "p_home_m15": round(p_home_m15, 5),
        "p_away_m15": round(p_away_m15, 5),
        "p_home_m25": round(p_home_m25, 5),
        "p_away_m25": round(p_away_m25, 5),
        "p_over": round(p_over, 5),
        "p_under": round(p_under, 5),
        "p_total_push": round(p_total_push, 5),
    }


def total_probs_for_line(
    lam_home_reg: float,
    lam_away_reg: float,
    total_line: float,
    *,
    corr_rho: float = NHL_DEFAULT_POISSON_CORR,
    en_prob_1goal: float = NHL_DEFAULT_EN_PROB_ON_1GOAL_LEAD,
) -> tuple[float, float, float]:
    """Return `(p_over, p_under, p_push)` for any specific total line (e.g. 5.5, 6.0, 6.5, 7.5)."""
    res = evaluate_nhl_markets_from_lambdas(
        lam_home_reg,
        lam_away_reg,
        total_line=total_line,
        corr_rho=corr_rho,
        en_prob_1goal=en_prob_1goal,
    )
    return res["p_over"], res["p_under"], res["p_total_push"]


def spread_probs_for_line(
    lam_home_reg: float,
    lam_away_reg: float,
    home_spread: float,
    *,
    corr_rho: float = NHL_DEFAULT_POISSON_CORR,
    en_prob_1goal: float = NHL_DEFAULT_EN_PROB_ON_1GOAL_LEAD,
) -> tuple[float, float, float]:
    """Return `(p_home_cover, p_away_cover, p_push)` for any specific home spread (e.g. -1.5, +1.5, -2.5)."""
    res = evaluate_nhl_markets_from_lambdas(
        lam_home_reg,
        lam_away_reg,
        home_spread=home_spread,
        corr_rho=corr_rho,
        en_prob_1goal=en_prob_1goal,
    )
    return res["p_home_cover"], res["p_away_cover"], res["p_spread_push"]
