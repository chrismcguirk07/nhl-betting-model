"""Cached NHL data loaders: SportsDataverse schedules/boxscores/goalies + MoneyPuck 5v5/special-teams xG."""

from __future__ import annotations

import io
from pathlib import Path
import re
from typing import Iterable

import numpy as np
import pandas as pd
import requests

from nhl_model.config import (
    CURRENT_SEASON,
    DEFAULT_SEASONS,
    MONEYPUCK_TEAMS_URL,
    RAW_DIR,
    SDV_PLAYER_BOX_URL,
    SDV_SCHEDULE_URL,
    SDV_TEAM_BOX_URL,
    normalize_nhl_team,
)


def _download_parquet_cached(
    url: str,
    dest: Path,
    *,
    force_refresh: bool = False,
    timeout: int = 45,
) -> pd.DataFrame:
    if dest.exists() and dest.stat().st_size > 100 and not force_refresh:
        return pd.read_parquet(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    resp = requests.get(url, timeout=timeout, headers={"User-Agent": "nhl-betting-model/1.0"})
    resp.raise_for_status()
    tmp = dest.with_suffix(".parquet.tmp")
    tmp.write_bytes(resp.content)
    tmp.replace(dest)
    return pd.read_parquet(dest)


def normalize_goalie_key(name: str | None) -> str:
    """Normalize both 'J. Markstrom' (SDV) and 'Jacob Markstrom' (DailyFaceoff) to 'j_markstrom'."""
    if not name:
        return ""
    s = (
        str(name)
        .strip()
        .lower()
        .replace("é", "e")
        .replace("è", "e")
        .replace("ö", "o")
        .replace("ä", "a")
        .replace("ü", "u")
        .replace("å", "a")
        .replace("č", "c")
        .replace("š", "s")
        .replace("ž", "z")
        .replace("ř", "r")
        .replace("ň", "n")
        .replace("ě", "e")
        .replace("ý", "y")
        .replace("á", "a")
        .replace("í", "i")
        .replace("ó", "o")
        .replace("ú", "u")
    )
    tokens = [t for t in re.split(r"[^a-z]+", s) if t]
    if not tokens:
        return ""
    if len(tokens) == 1:
        return tokens[0]
    first_init = tokens[0][0]
    last_part = tokens[-1]
    return f"{first_init}_{last_part}"


def _parse_toi_minutes(val: object) -> float:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return 0.0
    s = str(val).strip()
    if ":" in s:
        parts = s.split(":")
        try:
            return float(parts[0]) + float(parts[1]) / 60.0
        except Exception:
            return 0.0
    try:
        return float(s)
    except Exception:
        return 0.0


def load_schedules(
    seasons: Iterable[int] = DEFAULT_SEASONS,
    *,
    refresh_current: bool = False,
    force_refresh: bool = False,
    regular_and_playoffs_only: bool = True,
) -> pd.DataFrame:
    """Load & cache NHL schedules across seasons (canonical 3-letter teams, deduped by game_id)."""
    frames: list[pd.DataFrame] = []
    for yr in sorted({int(s) for s in seasons}):
        dest = RAW_DIR / f"nhl_schedule_{yr}.parquet"
        refresh = force_refresh or (refresh_current and yr >= CURRENT_SEASON)
        try:
            df = _download_parquet_cached(SDV_SCHEDULE_URL.format(season=yr), dest, force_refresh=refresh)
            df["season"] = yr
            frames.append(df)
        except Exception as exc:
            print(f"[nhl-loader] Warning: failed to load schedule {yr}: {exc}", flush=True)
    if not frames:
        return pd.DataFrame()
    out = pd.concat(frames, ignore_index=True)
    out["game_id"] = pd.to_numeric(out["game_id"], errors="coerce")
    out = out.dropna(subset=["game_id"]).copy()
    out["game_id"] = out["game_id"].astype("int64")
    if regular_and_playoffs_only and "game_type" in out.columns:
        out = out[out["game_type"].astype(str).str.upper().isin(["R", "P"])].copy()
    out["home_team"] = out["home_team_abbr"].map(normalize_nhl_team)
    out["away_team"] = out["away_team_abbr"].map(normalize_nhl_team)
    out["game_date_str"] = pd.to_datetime(out["game_date"], errors="coerce").dt.strftime("%Y-%m-%d")
    out["game_date"] = pd.to_datetime(out["game_date"], errors="coerce").dt.tz_localize(None)
    for col in ("home_score", "away_score"):
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce")
    out["completed"] = (
        out["game_state"].astype(str).str.upper().isin(["OFF", "FINAL"])
        & out["home_score"].notna()
        & out["away_score"].notna()
    )
    out = out.drop_duplicates(subset=["game_id"], keep="last")
    out = out.sort_values(["game_date", "game_id"]).reset_index(drop=True)
    return out


def load_team_boxscores(
    seasons: Iterable[int] = DEFAULT_SEASONS,
    *,
    refresh_current: bool = False,
    force_refresh: bool = False,
) -> pd.DataFrame:
    """Load & cache NHL team boxscores (2 rows per game)."""
    frames: list[pd.DataFrame] = []
    for yr in sorted({int(s) for s in seasons}):
        dest = RAW_DIR / f"team_box_{yr}.parquet"
        refresh = force_refresh or (refresh_current and yr >= CURRENT_SEASON)
        try:
            df = _download_parquet_cached(SDV_TEAM_BOX_URL.format(season=yr), dest, force_refresh=refresh)
            df["season"] = yr
            frames.append(df)
        except Exception as exc:
            print(f"[nhl-loader] Warning: failed to load team_box {yr}: {exc}", flush=True)
    if not frames:
        return pd.DataFrame()
    out = pd.concat(frames, ignore_index=True)
    out["game_id"] = pd.to_numeric(out["game_id"], errors="coerce")
    out = out.dropna(subset=["game_id"]).copy()
    out["game_id"] = out["game_id"].astype("int64")
    out["team"] = out["team_abbrev"].map(normalize_nhl_team)
    out["game_date"] = pd.to_datetime(out["game_date"], errors="coerce").dt.tz_localize(None)
    for col in (
        "goals",
        "shots_on_goal",
        "pim",
        "hits",
        "blocked_shots",
        "giveaways",
        "takeaways",
        "power_play_goals",
        "faceoff_win_pctg",
        "saves",
        "save_pctg",
        "goals_against",
    ):
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce")
    out = out.drop_duplicates(subset=["game_id", "team"], keep="last")
    return out.sort_values(["game_date", "game_id"]).reset_index(drop=True)


def load_goalie_boxscores(
    seasons: Iterable[int] = DEFAULT_SEASONS,
    *,
    refresh_current: bool = False,
    force_refresh: bool = False,
) -> pd.DataFrame:
    """Load & cache NHL goalie appearances from SportsDataverse player_boxscores (`starter.notna()`)."""
    frames: list[pd.DataFrame] = []
    keep_cols = [
        "game_id",
        "season",
        "game_date",
        "home_away",
        "team_abbrev",
        "player_id",
        "player_name",
        "starter",
        "decision",
        "toi",
        "shots_against",
        "saves",
        "save_pctg",
        "goals_against",
        "even_strength_shots_against",
        "even_strength_goals_against",
        "power_play_shots_against",
        "power_play_goals_against",
    ]
    for yr in sorted({int(s) for s in seasons}):
        dest = RAW_DIR / f"player_box_{yr}.parquet"
        refresh = force_refresh or (refresh_current and yr >= CURRENT_SEASON)
        try:
            df = _download_parquet_cached(SDV_PLAYER_BOX_URL.format(season=yr), dest, force_refresh=refresh)
            if "starter" not in df.columns:
                continue
            g = df[df["starter"].notna()].copy()
            present = [c for c in keep_cols if c in g.columns]
            g = g[present].copy()
            g["season"] = yr
            frames.append(g)
        except Exception as exc:
            print(f"[nhl-loader] Warning: failed to load goalies {yr}: {exc}", flush=True)
    if not frames:
        return pd.DataFrame()
    out = pd.concat(frames, ignore_index=True)
    out["game_id"] = pd.to_numeric(out["game_id"], errors="coerce")
    out["player_id"] = pd.to_numeric(out["player_id"], errors="coerce")
    out = out.dropna(subset=["game_id"]).copy()
    out["game_id"] = out["game_id"].astype("int64")
    out["team"] = out["team_abbrev"].map(normalize_nhl_team)
    out["goalie_key"] = out["player_name"].map(normalize_goalie_key)
    out["starter"] = out["starter"].astype(bool)
    out["toi_min"] = out["toi"].map(_parse_toi_minutes)
    for col in (
        "shots_against",
        "saves",
        "save_pctg",
        "goals_against",
        "even_strength_shots_against",
        "even_strength_goals_against",
        "power_play_shots_against",
        "power_play_goals_against",
    ):
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce").fillna(0.0)
    out["game_date"] = pd.to_datetime(out["game_date"], errors="coerce").dt.tz_localize(None)
    out = out.drop_duplicates(subset=["game_id", "team", "player_id"], keep="last")
    return out.sort_values(["game_date", "game_id"]).reset_index(drop=True)


def load_moneypuck_team_games(
    seasons: Iterable[int] = DEFAULT_SEASONS,
    *,
    force_refresh: bool = False,
) -> pd.DataFrame:
    """Download & cache MoneyPuck game-by-game team xG/Corsi/High-Danger stats (filtered to target seasons).

    Note: MoneyPuck uses start-year `season` (e.g. `2024` = 2024-25 season), whereas SportsDataverse
    uses end-year `season` (`2025` = 2024-25 season). We normalize `season` to the SDV end-year
    convention (`mp_season + 1`) and join directly on official NHL `game_id`!
    """
    min_sdv = min(int(s) for s in seasons)
    max_sdv = max(int(s) for s in seasons)
    cache_path = RAW_DIR / f"moneypuck_teams_{min_sdv}_{max_sdv}.parquet"
    if cache_path.exists() and cache_path.stat().st_size > 1000 and not force_refresh:
        return pd.read_parquet(cache_path)

    use_cols = [
        "team",
        "season",
        "gameId",
        "opposingTeam",
        "home_or_away",
        "gameDate",
        "situation",
        "iceTime",
        "xGoalsPercentage",
        "corsiPercentage",
        "fenwickPercentage",
        "xGoalsFor",
        "flurryScoreVenueAdjustedxGoalsFor",
        "shotsOnGoalFor",
        "goalsFor",
        "penaltiesFor",
        "highDangerShotsFor",
        "highDangerxGoalsFor",
        "highDangerGoalsFor",
        "xGoalsAgainst",
        "flurryScoreVenueAdjustedxGoalsAgainst",
        "shotsOnGoalAgainst",
        "goalsAgainst",
        "penaltiesAgainst",
        "highDangerShotsAgainst",
        "highDangerxGoalsAgainst",
        "highDangerGoalsAgainst",
    ]
    print("[nhl-loader] Streaming MoneyPuck game-by-game team xG dataset...", flush=True)
    use_cols_set = set(use_cols)
    valid_sits = {"all", "5on5", "5on4", "4on5"}
    kept_chunks: list[pd.DataFrame] = []
    with requests.get(
        MONEYPUCK_TEAMS_URL,
        timeout=120,
        headers={"User-Agent": "nhl-betting-model/1.0"},
        stream=True,
    ) as resp:
        resp.raise_for_status()
        resp.raw.decode_content = True
        for chunk in pd.read_csv(
            resp.raw,
            usecols=lambda c: c in use_cols_set,
            chunksize=25_000,
            low_memory=False,
        ):
            s_col = pd.to_numeric(chunk["season"], errors="coerce") + 1
            mask = (s_col >= min_sdv) & (s_col <= max_sdv) & chunk["situation"].isin(valid_sits)
            if not mask.any():
                continue
            sub = chunk.loc[mask].copy()
            sub["season"] = s_col.loc[mask].astype("int64")
            kept_chunks.append(sub)
    df = pd.concat(kept_chunks, ignore_index=True) if kept_chunks else pd.DataFrame(columns=use_cols)
    df["game_id"] = pd.to_numeric(df["gameId"], errors="coerce")
    df = df.dropna(subset=["game_id"]).copy()
    df["game_id"] = df["game_id"].astype("int64")
    df["team"] = df["team"].map(normalize_nhl_team)
    df["opponent"] = df["opposingTeam"].map(normalize_nhl_team)
    df["season"] = df["season"].astype("int64")
    df["is_home"] = df["home_or_away"].astype(str).str.upper() == "HOME"
    df = df.drop(columns=["gameId", "opposingTeam", "home_or_away"], errors="ignore")
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache_path.with_suffix(".parquet.tmp")
    df.to_parquet(tmp, index=False)
    tmp.replace(cache_path)
    print(f"[nhl-loader] Cached MoneyPuck team games: {len(df):,} rows -> {cache_path.name}", flush=True)
    return df.reset_index(drop=True)
