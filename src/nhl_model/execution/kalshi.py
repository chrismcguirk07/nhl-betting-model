"""Live Kalshi NHL Spreads (`KXNHLSPREAD`) & Totals (`KXNHLTOTAL`) order-book fetcher & matcher."""

from __future__ import annotations

from datetime import datetime
import re
from typing import Any

import requests

from nhl_model.config import NHL_TEAMS, normalize_nhl_team
from nhl_model.models.pricing import (
    ev_at_exchange_price,
    fractional_kelly,
    prob_to_american,
    spread_probs_for_line,
    total_probs_for_line,
)

KALSHI_MARKETS_URL = "https://api.elections.kalshi.com/trade-api/v2/markets"
_MONTH_MAP = {
    "JAN": "01", "FEB": "02", "MAR": "03", "APR": "04", "MAY": "05", "JUN": "06",
    "JUL": "07", "AUG": "08", "SEP": "09", "OCT": "10", "NOV": "11", "DEC": "12",
}
_KALSHI_TEAM_CODES = set(NHL_TEAMS.keys()) | {"LA", "NJ", "SJ", "TB", "WAS", "MON", "NAS", "CAL", "WIN"}


def _parse_dollars(val: Any) -> float | None:
    if val is None:
        return None
    try:
        f = float(val)
        return round(f, 4) if 0.0 < f < 1.0 else None
    except Exception:
        return None


def _parse_kalshi_event_teams(event_ticker: str) -> tuple[str, str, str]:
    """Parse `KXNHLSPREAD-26DEC17TORNJ` -> `('2026-12-17', 'TOR', 'NJD')` (date, away, home)."""
    parts = str(event_ticker or "").upper().split("-")
    if len(parts) < 2:
        return "", "", ""
    code = parts[1]
    m = re.match(r"^(\d{2})([A-Z]{3})(\d{2})([A-Z]{4,6})$", code)
    if not m:
        return "", "", ""
    yy, mon, dd, teams_str = m.groups()
    mm = _MONTH_MAP.get(mon)
    if not mm:
        return "", "", ""
    date_str = f"20{yy}-{mm}-{dd}"

    for split_i in (3, 2):
        left = teams_str[:split_i]
        right = teams_str[split_i:]
        if left in _KALSHI_TEAM_CODES and right in _KALSHI_TEAM_CODES:
            return date_str, normalize_nhl_team(left), normalize_nhl_team(right)
    return date_str, "", ""


def fetch_kalshi_nhl_markets(*, timeout: int = 12) -> dict[str, list[dict[str, Any]]]:
    """Fetch open Kalshi `KXNHLSPREAD` and `KXNHLTOTAL` binary contracts."""
    out: dict[str, list[dict[str, Any]]] = {"spread": [], "total": []}
    for series, bucket in (("KXNHLSPREAD", "spread"), ("KXNHLTOTAL", "total")):
        cursor: str | None = None
        for _ in range(8):
            params: dict[str, Any] = {"series_ticker": series, "status": "open", "limit": 200}
            if cursor:
                params["cursor"] = cursor
            try:
                r = requests.get(KALSHI_MARKETS_URL, params=params, timeout=timeout)
                if r.status_code != 200:
                    break
                body = r.json()
            except Exception:
                break
            for m in body.get("markets") or []:
                ev_tk = str(m.get("event_ticker") or "")
                gdate, away, home = _parse_kalshi_event_teams(ev_tk)
                if not away or not home:
                    continue
                yes_ask = _parse_dollars(m.get("yes_ask_dollars"))
                no_ask = _parse_dollars(m.get("no_ask_dollars"))
                yes_bid = _parse_dollars(m.get("yes_bid_dollars"))
                no_bid = _parse_dollars(m.get("no_bid_dollars"))
                if yes_ask is None and no_ask is None:
                    continue
                strike = m.get("floor_strike")
                try:
                    strike_f = float(strike) if strike is not None else None
                except Exception:
                    strike_f = None
                if strike_f is None:
                    m_st = re.search(r"over\s+(\d+(?:\.\d+)?)", str(m.get("title") or ""), flags=re.I)
                    if m_st:
                        strike_f = float(m_st.group(1))
                if strike_f is None:
                    continue

                entry: dict[str, Any] = {
                    "ticker": str(m.get("ticker") or ""),
                    "event_ticker": ev_tk,
                    "game_date": gdate,
                    "away_team": away,
                    "home_team": home,
                    "title": str(m.get("title") or ""),
                    "strike": strike_f,
                    "yes_ask": yes_ask,
                    "yes_bid": yes_bid,
                    "no_ask": no_ask,
                    "no_bid": no_bid,
                    "volume": float(m.get("volume_fp") or m.get("volume") or 0.0),
                }
                if bucket == "spread":
                    # Suffix e.g. `-OTT2` or title `"Ottawa wins by over 1.5 goals"` -> identify team winning by > strike
                    tk_tail = str(m.get("ticker") or "").split("-")[-1]
                    tk_team = re.sub(r"\d+$", "", tk_tail)
                    win_team = normalize_nhl_team(tk_team)
                    if win_team not in {away, home}:
                        # Fallback to title prefix before "wins by"
                        mt = re.match(r"^(.*?)\s+wins\s+by", entry["title"], flags=re.I)
                        if mt:
                            win_team = normalize_nhl_team(mt.group(1))
                    if win_team not in {away, home}:
                        continue
                    entry["win_team"] = win_team
                out[bucket].append(entry)
            cursor = body.get("cursor")
            if not cursor:
                break
    return out


def _logit(p: float) -> float:
    import math
    pc = min(max(float(p), 0.02), 0.98)
    return math.log(pc / (1.0 - pc))


def _sigmoid(z: float) -> float:
    import math
    zc = min(max(float(z), -10.0), 10.0)
    return 1.0 / (1.0 + math.exp(-zc))


def match_kalshi_markets_to_game(
    game: dict[str, Any],
    kalshi_markets: dict[str, list[dict[str, Any]]],
    *,
    lam_home_reg: float,
    lam_away_reg: float,
    en_prob_1goal: float,
    anchored_spread_logit_delta: float = 0.0,
    anchored_over_logit_delta: float = 0.0,
) -> dict[str, Any]:
    """Match & fee-adjust Kalshi `KXNHLSPREAD` and `KXNHLTOTAL` quotes using log-odds calibration."""
    away = normalize_nhl_team(game.get("away_team"))
    home = normalize_nhl_team(game.get("home_team"))
    gdate = str(game.get("game_date_str") or game.get("game_date") or "")[:10]
    mkt_hs = game.get("home_spread")
    try:
        mkt_hs_f: float | None = float(mkt_hs) if mkt_hs is not None else None
    except Exception:
        mkt_hs_f = None
    mkt_tl = game.get("total_line")
    try:
        mkt_tl_f: float | None = float(mkt_tl) if mkt_tl is not None else None
    except Exception:
        mkt_tl_f = None

    def _same_game(m: dict[str, Any]) -> bool:
        if m.get("away_team") != away or m.get("home_team") != home:
            return False
        md = str(m.get("game_date") or "")[:10]
        return (not md) or (not gdate) or md == gdate

    spread_quotes: list[dict[str, Any]] = []
    for m in kalshi_markets.get("spread") or []:
        if not _same_game(m):
            continue
        strike = float(m["strike"])
        win_team = str(m["win_team"])
        if strike not in {1.5, 2.5}:
            continue
        home_sp = -strike if win_team == home else strike
        # True main puck line MUST match the market's favorite/underdog orientation (never reverse underdog -1.5!)
        is_main = (strike == 1.5) and (mkt_hs_f is None or abs(home_sp - mkt_hs_f) < 0.01)
        p_h, p_a, _ = spread_probs_for_line(lam_home_reg, lam_away_reg, home_sp, en_prob_1goal=en_prob_1goal)
        shift_w = 1.0 if is_main else 0.0
        p_h_adj = _sigmoid(_logit(p_h) + shift_w * anchored_spread_logit_delta)
        p_a_adj = 1.0 - p_h_adj
        p_yes = p_h_adj if win_team == home else p_a_adj
        p_no = 1.0 - p_yes
        opp_team = away if win_team == home else home

        for side_code, ask_p, prob_side, lbl, team_pick, line_signed in (
            ("yes", m.get("yes_ask"), p_yes, f"{win_team} -{strike:g}", win_team, -strike),
            ("no", m.get("no_ask"), p_no, f"{opp_team} +{strike:g}", opp_team, +strike),
        ):
            if ask_p is None or ask_p <= 0.03 or ask_p >= 0.97:
                continue
            ev = ev_at_exchange_price(prob_side, ask_p, fee_mode="kalshi")
            odds_eq = prob_to_american(ask_p)
            spread_quotes.append(
                {
                    "venue": "Kalshi",
                    "ticker": m["ticker"],
                    "action_side": side_code,
                    "label": lbl,
                    "team": team_pick,
                    "line": line_signed,
                    "is_main_line": is_main,
                    "ask_price": round(float(ask_p), 4),
                    "american_odds": odds_eq,
                    "model_prob": round(prob_side, 4),
                    "ev_pct": round(ev * 100.0, 2),
                    "kelly_pct": round(fractional_kelly(prob_side, odds_eq) * 100.0, 2),
                }
            )

    total_quotes: list[dict[str, Any]] = []
    for m in kalshi_markets.get("total") or []:
        if not _same_game(m):
            continue
        strike = float(m["strike"])
        if strike < 4.5 or strike > 8.5:
            continue
        is_main = (mkt_tl_f is not None and abs(strike - mkt_tl_f) <= 0.51) or (mkt_tl_f is None and strike in {5.5, 6.5})
        p_ov, p_un, _ = total_probs_for_line(lam_home_reg, lam_away_reg, strike, en_prob_1goal=en_prob_1goal)
        shift_w = 1.0 if (mkt_tl_f is not None and abs(strike - mkt_tl_f) < 0.01) else (0.5 if is_main else 0.0)
        p_ov_adj = _sigmoid(_logit(p_ov) + shift_w * anchored_over_logit_delta)
        p_un_adj = 1.0 - p_ov_adj

        for side_code, ask_p, prob_side, lbl, dir_side in (
            ("yes", m.get("yes_ask"), p_ov_adj, f"OVER {strike:g}", "OVER"),
            ("no", m.get("no_ask"), p_un_adj, f"UNDER {strike:g}", "UNDER"),
        ):
            if ask_p is None or ask_p <= 0.03 or ask_p >= 0.97:
                continue
            ev = ev_at_exchange_price(prob_side, ask_p, fee_mode="kalshi")
            odds_eq = prob_to_american(ask_p)
            total_quotes.append(
                {
                    "venue": "Kalshi",
                    "ticker": m["ticker"],
                    "action_side": side_code,
                    "label": lbl,
                    "direction": dir_side,
                    "line": strike,
                    "is_main_line": is_main,
                    "ask_price": round(float(ask_p), 4),
                    "american_odds": odds_eq,
                    "model_prob": round(prob_side, 4),
                    "ev_pct": round(ev * 100.0, 2),
                    "kelly_pct": round(fractional_kelly(prob_side, odds_eq) * 100.0, 2),
                }
            )

    spread_quotes.sort(key=lambda x: (not x["is_main_line"], -x["ev_pct"]))
    total_quotes.sort(key=lambda x: (not x["is_main_line"], -x["ev_pct"]))
    main_sp = [q for q in spread_quotes if q["is_main_line"]]
    main_tot = [q for q in total_quotes if q["is_main_line"]]
    return {
        "spread_quotes": spread_quotes,
        "total_quotes": total_quotes,
        "best_spread": max(main_sp, key=lambda x: x["ev_pct"]) if main_sp else None,
        "best_total": max(main_tot, key=lambda x: x["ev_pct"]) if main_tot else None,
    }
