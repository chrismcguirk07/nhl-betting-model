"""Historical & Live ESPN NHL Odds (Opening & Closing Puck Lines + Totals + exact American odds) + DailyFaceoff Starting Goalies."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import json
from pathlib import Path
import re
from typing import Any, Iterable
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests

from nhl_model.config import CURRENT_SEASON, ODDS_SEASONS, RAW_DIR, normalize_nhl_team
from nhl_model.data.loader import normalize_goalie_key

ET_TZ = ZoneInfo("America/New_York")
ESPN_SB_URL = "https://site.api.espn.com/apis/site/v2/sports/hockey/nhl/scoreboard"
ESPN_ODDS_URL = "https://sports.core.api.espn.com/v2/sports/hockey/leagues/nhl/events/{eid}/competitions/{eid}/odds"
DAILYFACEOFF_URL = "https://www.dailyfaceoff.com/starting-goalies"

_PREFERRED_PROVIDERS = ("draftkings", "espn bet", "caesars", "fanduel", "betmgm", "consensus")


def _safe_float(val: Any) -> float | None:
    if val is None:
        return None
    if isinstance(val, (int, float)):
        return None if np.isnan(val) else float(val)
    s = str(val).strip().upper()
    if not s or s in {"NONE", "NULL", "N/A", "OFF", "-"}:
        return None
    if s in {"EVEN", "EV", "PK", "PICK"}:
        return 100.0
    m = re.search(r"([+-]?\d+(?:\.\d+)?)", s)
    if not m:
        return None
    try:
        return float(m.group(1))
    except Exception:
        return None


def _pick_best_odds_item(items: list[dict[str, Any]]) -> dict[str, Any] | None:
    if not items:
        return None
    def _rank(it: dict[str, Any]) -> tuple[int, int]:
        prov = str(((it.get("provider") or {}).get("name") or "")).strip().lower()
        p_idx = len(_PREFERRED_PROVIDERS)
        for i, pref in enumerate(_PREFERRED_PROVIDERS):
            if pref in prov:
                p_idx = i
                break
        has_both = 0 if (it.get("spread") is not None and it.get("overUnder") is not None) else 1
        return (has_both, p_idx)
    return min(items, key=_rank)


def _extract_odds_fields(item: dict[str, Any]) -> dict[str, Any]:
    """Parse exact opening & closing NHL puck-line spread, American spread odds, total, Over/Under odds, and ML."""
    ho = item.get("homeTeamOdds") or {}
    ao = item.get("awayTeamOdds") or {}
    ho_open = ho.get("open") or {}
    ao_open = ao.get("open") or {}
    ho_close = ho.get("close") or {}
    ao_close = ao.get("close") or {}
    top_open = item.get("open") or {}
    top_close = item.get("close") or {}

    def _nested_american(d: dict[str, Any], key: str) -> float | None:
        sub = d.get(key)
        if isinstance(sub, dict):
            return _safe_float(sub.get("american") or sub.get("alternateDisplayValue") or sub.get("value"))
        return _safe_float(sub)

    # Closing / current home spread (negative means home is favored, e.g. -1.5; positive means home +1.5)
    home_spread = _safe_float(item.get("spread"))
    if home_spread is None:
        home_spread = _nested_american(ho_close, "pointSpread") or _nested_american(ho_open, "pointSpread")

    home_spread_odds = _safe_float(ho.get("spreadOdds")) or _nested_american(ho_close, "spread")
    away_spread_odds = _safe_float(ao.get("spreadOdds")) or _nested_american(ao_close, "spread")
    open_home_spread = _nested_american(ho_open, "pointSpread")
    open_home_spread_odds = _nested_american(ho_open, "spread")
    open_away_spread_odds = _nested_american(ao_open, "spread")

    # Totals (current/close + open)
    total_line = _safe_float(item.get("overUnder")) or _nested_american(top_close, "total")
    over_odds = _safe_float(item.get("overOdds")) or _nested_american(top_close, "over")
    under_odds = _safe_float(item.get("underOdds")) or _nested_american(top_close, "under")
    open_total = _nested_american(top_open, "total")
    open_over_odds = _nested_american(top_open, "over")
    open_under_odds = _nested_american(top_open, "under")

    # Moneylines (de-vigged implied strength + CLV reference)
    home_ml = _safe_float(ho.get("moneyLine")) or _nested_american(ho_close, "moneyLine")
    away_ml = _safe_float(ao.get("moneyLine")) or _nested_american(ao_close, "moneyLine")
    open_home_ml = _nested_american(ho_open, "moneyLine")
    open_away_ml = _nested_american(ao_open, "moneyLine")

    return {
        "provider": str(((item.get("provider") or {}).get("name") or "")),
        "home_spread": home_spread,
        "home_spread_odds": home_spread_odds,
        "away_spread_odds": away_spread_odds,
        "open_home_spread": open_home_spread,
        "open_home_spread_odds": open_home_spread_odds,
        "open_away_spread_odds": open_away_spread_odds,
        "total_line": total_line,
        "over_odds": over_odds,
        "under_odds": under_odds,
        "open_total": open_total,
        "open_over_odds": open_over_odds,
        "open_under_odds": open_under_odds,
        "home_ml": home_ml,
        "away_ml": away_ml,
        "open_home_ml": open_home_ml,
        "open_away_ml": open_away_ml,
    }


def _fetch_espn_scoreboard_date(ymd: str, timeout: int = 10) -> list[dict[str, Any]]:
    """Fetch ESPN NHL scoreboard events for a single YYYYMMDD date."""
    try:
        r = requests.get(
            ESPN_SB_URL,
            params={"dates": ymd},
            timeout=timeout,
            headers={"User-Agent": "nhl-betting-model/1.0"},
        )
        if r.status_code != 200:
            return []
        evs = r.json().get("events") or []
    except Exception:
        return []

    rows: list[dict[str, Any]] = []
    for ev in evs:
        if not isinstance(ev, dict):
            continue
        eid = str(ev.get("id") or "").strip()
        comp = (ev.get("competitions") or [{}])[0]
        comps = comp.get("competitors") or []
        home_c = next((c for c in comps if str(c.get("homeAway") or "").lower() == "home"), None)
        away_c = next((c for c in comps if str(c.get("homeAway") or "").lower() == "away"), None)
        if not eid or not home_c or not away_c:
            continue
        h_abbr = normalize_nhl_team((home_c.get("team") or {}).get("abbreviation"))
        a_abbr = normalize_nhl_team((away_c.get("team") or {}).get("abbreviation"))
        st_type = ((comp.get("status") or {}).get("type") or {})
        state = str(st_type.get("state") or "pre").lower()
        detail = str(st_type.get("shortDetail") or st_type.get("detail") or "")
        rows.append(
            {
                "espn_event_id": eid,
                "espn_date_ymd": ymd,
                "game_date_str": f"{ymd[:4]}-{ymd[4:6]}-{ymd[6:8]}",
                "tipoff_utc": str(ev.get("date") or ""),
                "home_team": h_abbr,
                "away_team": a_abbr,
                "home_score": _safe_float(home_c.get("score")),
                "away_score": _safe_float(away_c.get("score")),
                "state": state,
                "status_detail": detail,
                "inline_odds": comp.get("odds") or [],
            }
        )
    return rows


def _fetch_espn_core_odds_for_event(eid: str, timeout: int = 10) -> dict[str, Any] | None:
    try:
        r = requests.get(
            ESPN_ODDS_URL.format(eid=eid),
            timeout=timeout,
            headers={"User-Agent": "nhl-betting-model/1.0"},
        )
        if r.status_code != 200:
            return None
        items = r.json().get("items") or []
        best = _pick_best_odds_item(items)
        if not best:
            return None
        return _extract_odds_fields(best)
    except Exception:
        return None


def fetch_season_odds(
    season: int,
    schedule_df: pd.DataFrame,
    *,
    max_workers: int = 28,
    force_refresh: bool = False,
) -> pd.DataFrame:
    """Incrementally fetch & cache historical ESPN NHL odds for a season, matched to SDV `game_id`."""
    dest = RAW_DIR / f"espn_nhl_odds_{season}.parquet"
    existing = pd.DataFrame()
    if dest.exists() and dest.stat().st_size > 100 and not force_refresh:
        existing = pd.read_parquet(dest)

    sub = schedule_df[(schedule_df["season"] == int(season)) & (schedule_df["completed"] == True)].copy()  # noqa: E712
    if sub.empty:
        return existing

    done_gids: set[int] = set()
    if not existing.empty and "game_id" in existing.columns:
        done_gids = {int(g) for g in existing["game_id"].dropna().unique()}

    todo = sub[~sub["game_id"].isin(done_gids)].copy()
    if todo.empty:
        return existing

    # Build lookup (date_str, away_team, home_team) -> game_id (also allow +/-1 day UTC/ET tolerance)
    key_to_gid: dict[tuple[str, str, str], int] = {}
    dates_to_fetch: set[str] = set()
    for row in todo.itertuples(index=False):
        gd = str(row.game_date_str)
        a = str(row.away_team)
        h = str(row.home_team)
        gid = int(row.game_id)
        key_to_gid[(gd, a, h)] = gid
        dates_to_fetch.add(gd.replace("-", ""))

    print(
        f"[nhl-odds] Season {season}: fetching ESPN scoreboard for {len(dates_to_fetch)} dates ({len(todo)} games)...",
        flush=True,
    )
    espn_events: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=min(24, max(1, len(dates_to_fetch)))) as pool:
        futs = [pool.submit(_fetch_espn_scoreboard_date, ymd) for ymd in sorted(dates_to_fetch)]
        for fut in as_completed(futs):
            espn_events.extend(fut.result())

    # Match ESPN events -> SDV game_id
    matched_eids: list[tuple[int, dict[str, Any]]] = []
    seen_gid: set[int] = set()
    for ev in espn_events:
        k = (ev["game_date_str"], ev["away_team"], ev["home_team"])
        gid = key_to_gid.get(k)
        if gid is not None and gid not in seen_gid:
            seen_gid.add(gid)
            matched_eids.append((gid, ev))

    print(
        f"[nhl-odds] Season {season}: matched {len(matched_eids)}/{len(todo)} games -> fetching core odds...",
        flush=True,
    )
    new_rows: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        fut_map = {
            pool.submit(_fetch_espn_core_odds_for_event, ev["espn_event_id"]): (gid, ev)
            for gid, ev in matched_eids
        }
        for fut in as_completed(fut_map):
            gid, ev = fut_map[fut]
            odds = fut.result()
            if not odds:
                continue
            new_rows.append(
                {
                    "game_id": gid,
                    "season": int(season),
                    "espn_event_id": ev["espn_event_id"],
                    "game_date_str": ev["game_date_str"],
                    "away_team": ev["away_team"],
                    "home_team": ev["home_team"],
                    **odds,
                }
            )

    if new_rows:
        df_new = pd.DataFrame(new_rows)
        combined = pd.concat([existing, df_new], ignore_index=True) if not existing.empty else df_new
        combined = combined.drop_duplicates(subset=["game_id"], keep="last").sort_values("game_id").reset_index(drop=True)
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(".parquet.tmp")
        combined.to_parquet(tmp, index=False)
        tmp.replace(dest)
        print(f"[nhl-odds] Season {season}: saved {len(combined)} odds rows -> {dest.name}", flush=True)
        return combined
    return existing


def load_historical_odds(
    seasons: Iterable[int] = ODDS_SEASONS,
    schedule_df: pd.DataFrame | None = None,
    *,
    refresh_current: bool = False,
) -> pd.DataFrame:
    """Load cached historical ESPN NHL odds across seasons (optionally refreshing current season)."""
    frames: list[pd.DataFrame] = []
    for yr in sorted({int(s) for s in seasons}):
        dest = RAW_DIR / f"espn_nhl_odds_{yr}.parquet"
        if refresh_current and yr >= CURRENT_SEASON and schedule_df is not None:
            df = fetch_season_odds(yr, schedule_df)
        elif dest.exists() and dest.stat().st_size > 100:
            df = pd.read_parquet(dest)
        elif schedule_df is not None:
            df = fetch_season_odds(yr, schedule_df)
        else:
            df = pd.DataFrame()
        if not df.empty:
            frames.append(df)
    if not frames:
        return pd.DataFrame()
    out = pd.concat(frames, ignore_index=True)
    out["game_id"] = pd.to_numeric(out["game_id"], errors="coerce")
    out = out.dropna(subset=["game_id"]).copy()
    out["game_id"] = out["game_id"].astype("int64")
    return out.drop_duplicates(subset=["game_id"], keep="last").reset_index(drop=True)


def fetch_dailyfaceoff_goalies(timeout: int = 12) -> dict[tuple[str, str], dict[str, Any]]:
    """Fetch confirmed & projected NHL starting goalies from DailyFaceoff `__NEXT_DATA__` JSON.

    Keyed by `(away_team, home_team)` canonical 3-letter abbreviations.
    """
    try:
        r = requests.get(
            DAILYFACEOFF_URL,
            timeout=timeout,
            headers={
                "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0 Safari/537.36"
            },
        )
        if r.status_code != 200:
            return {}
        m = re.search(r'<script id="__NEXT_DATA__" type="application/json">(.*?)</script>', r.text)
        if not m:
            return {}
        payload = json.loads(m.group(1))
        games = (((payload.get("props") or {}).get("pageProps") or {}).get("data") or [])
    except Exception:
        return {}

    out: dict[tuple[str, str], dict[str, Any]] = {}
    for g in games:
        if not isinstance(g, dict):
            continue
        home = normalize_nhl_team(g.get("homeTeamAbbreviation") or g.get("homeTeamName"))
        away = normalize_nhl_team(g.get("awayTeamAbbreviation") or g.get("awayTeamName"))
        if not home or not away:
            continue
        h_name = str(g.get("homeGoalieName") or "").strip()
        a_name = str(g.get("awayGoalieName") or "").strip()
        h_stat_raw = str(g.get("homeNewsStrengthName") or "").strip()
        a_stat_raw = str(g.get("awayNewsStrengthName") or "").strip()
        h_status = h_stat_raw if h_stat_raw else ("Projected" if h_name else "Unconfirmed")
        a_status = a_stat_raw if a_stat_raw else ("Projected" if a_name else "Unconfirmed")
        h_conf = h_status.lower() == "confirmed"
        a_conf = a_status.lower() == "confirmed"
        out[(away, home)] = {
            "home_goalie_name": h_name,
            "away_goalie_name": a_name,
            "home_goalie_key": normalize_goalie_key(h_name),
            "away_goalie_key": normalize_goalie_key(a_name),
            "home_goalie_status": h_status,
            "away_goalie_status": a_status,
            "home_goalie_confirmed": h_conf,
            "away_goalie_confirmed": a_conf,
            "both_goalies_confirmed": bool(h_conf and a_conf),
            "home_goalie_sv_pct": _safe_float(g.get("homeGoalieSavePercentage")),
            "away_goalie_sv_pct": _safe_float(g.get("awayGoalieSavePercentage")),
            "home_goalie_gaa": _safe_float(g.get("homeGoalieGoalsAgainstAvg")),
            "away_goalie_gaa": _safe_float(g.get("awayGoalieGoalsAgainstAvg")),
            "source": "DailyFaceoff",
        }
    return out


def fetch_live_espn_nhl_slate(date_str: str | None = None, *, timeout: int = 12) -> list[dict[str, Any]]:
    """Fetch today's live ESPN NHL slate + exact core odds (open & current puck line + total + ML)."""
    dt_str = date_str or datetime.now(ET_TZ).strftime("%Y-%m-%d")
    ymd = dt_str.replace("-", "")
    events = _fetch_espn_scoreboard_date(ymd, timeout=timeout)
    if not events:
        return []

    # Enrich each event with core odds in parallel so we always get exact spread/total open & current odds
    def _enrich(ev: dict[str, Any]) -> dict[str, Any]:
        core = _fetch_espn_core_odds_for_event(ev["espn_event_id"], timeout=timeout)
        if not core and ev.get("inline_odds"):
            best = _pick_best_odds_item(ev["inline_odds"])
            if best:
                core = _extract_odds_fields(best)
        odds = core or {}
        row = {k: v for k, v in ev.items() if k != "inline_odds"}
        row.update(odds)
        row["matchup"] = f"{row['away_team']} @ {row['home_team']}"
        return row

    enriched: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=min(12, len(events))) as pool:
        futs = [pool.submit(_enrich, ev) for ev in events]
        for fut in as_completed(futs):
            enriched.append(fut.result())

    enriched.sort(key=lambda x: (x.get("tipoff_utc") or "", x.get("matchup") or ""))
    return enriched
