# NHL Spreads (Puck Line) & Totals Betting Model

Strictly walk-forward backtested, leakage-free NHL quantitative model covering **Puck Lines (`-1.5` / `+1.5`)** and **Game Totals (`5.5` / `6.0` / `6.5`)** with live **DailyFaceoff confirmed starting goalies**, **Kalshi (`KXNHLSPREAD` / `KXNHLTOTAL`)**, and **Novig V3 (`NHL`)** execution.

## Architecture
1. **Strictly Pre-Game Sequential Features (2021–2027, 9,289 games):**
   - **MoneyPuck 5v5 / 5v4 / 4v5 xG & High-Danger Chances** (`flurryScoreVenueAdjustedxGoalsFor/Against`, Corsi%, penalties drawn/taken).
   - **Empirical-Bayes Starting Goalie GSAx/60 & Save% Above Expected** (shrinkage prior `14` starts, backup goalie flag, goalie B2B fatigue).
   - **Schedule, Travel & Altitude Physics:** rest differential, road back-to-backs, 3-in-4 / 4-in-6 density, Haversine arena travel miles, timezone shifts, Denver (`COL`) & Salt Lake (`UTA`) altitude vs. B2B visitors.
2. **Stage 1 — Hockey-Physics Regulation Goal Simulator:**
   - Ridge + Poisson LightGBM regulation goal intensities $(\lambda_{\text{home}}, \lambda_{\text{away}})$ mapped through an exact bivariate Poisson + **NHL OT/SO (+1 goal, zero ties)** + **Empty-Net conversion** joint score matrix (empirically calibrated on training seasons only).
3. **Stage 2 — True Log-Odds Offset Residual Calibration:**
   - Anchors on power-devigged sportsbook odds (`init_score = logit(p_mkt)`) with L2-regularized offset logistic + shallow LightGBM residuals.

## Walk-Forward Out-of-Sample Results (2024–2027, 4,742 Games)
- **Puck Line Calibration (`n = 4,579`):** Brier **`0.22839`** (beats closing market `0.22851`), Log-Loss **`0.64896`** (beats market `0.64924`).
- **Puck Line Aligned (`EV >= 3.0%` vs closing lines, `n = 106`):** `48.1%` win rate, **`+4.64%` Book ROI**, **`+8.82%` Exchange (3% fee) ROI** (`+7.87%` Book / `+12.01%` Exch at `>= 4.0%`).
- **Totals Aligned (`EV >= 4.0%` vs closing lines, `n = 178`):** `55.1%` win rate, **`+7.42%` Book ROI**, **`+10.39%` Exchange (3% fee) ROI**; vs opening lines (`>= 3.0%` originating, `n = 1,920`): `53.0%`, **`+5.00%` Exchange ROI**, **`+0.82%` CLV**.
- **Validated Live Guardrails:** Confirmed starting goalies required on both sides; blocks `AWAY_FAV_-1.5` (`29.2%` / `-25.3%` OOF) and `UNDER <= 5.5` (`38.9%` / `-19.0%` OOF).
