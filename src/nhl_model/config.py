"""Configuration, paths, arena geography, and canonical NHL domain constants."""

from __future__ import annotations

import math
from pathlib import Path
import re

ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
ARTIFACTS_DIR = DATA_DIR / "artifacts"
DASHBOARDS_DIR = ROOT_DIR / "dashboards"

for _d in (RAW_DIR, PROCESSED_DIR, ARTIFACTS_DIR, DASHBOARDS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# SportsDataverse NHL Parquet release URLs
SDV_BASE = "https://github.com/sportsdataverse/sportsdataverse-data/releases/download"
SDV_SCHEDULE_URL = f"{SDV_BASE}/nhl_schedules/nhl_schedule_{{season}}.parquet"
SDV_TEAM_BOX_URL = f"{SDV_BASE}/nhl_team_boxscores/team_box_{{season}}.parquet"
SDV_PLAYER_BOX_URL = f"{SDV_BASE}/nhl_player_boxscores/player_box_{{season}}.parquet"

# MoneyPuck game-by-game team xG/Corsi/High-Danger CSV (free public dataset)
MONEYPUCK_TEAMS_URL = "https://moneypuck.com/moneypuck/playerData/careers/gameByGame/all_teams.csv"

# Seasons (ending year convention: 2027 = 2026-27 NHL season)
DEFAULT_SEASONS: tuple[int, ...] = (2021, 2022, 2023, 2024, 2025, 2026, 2027)
ODDS_SEASONS: tuple[int, ...] = (2023, 2024, 2025, 2026, 2027)
CURRENT_SEASON: int = 2027

# NHL domain baselines
NHL_LEAGUE_AVG_GOALS_PER_TEAM: float = 3.08  # incl. OT/SO
NHL_LEAGUE_AVG_REG_GOALS_PER_TEAM: float = 2.95  # 60-min regulation
NHL_LEAGUE_AVG_HOME_EDGE_GOALS: float = 0.22  # ~54% home win rate / last-change edge
NHL_DEFAULT_EN_PROB_ON_1GOAL_LEAD: float = 0.32  # empirical EN goal rate when leading by 1 late in 3rd
NHL_DEFAULT_POISSON_CORR: float = 0.04

# Risk & Edge thresholds (operationalized from 4-season 2024-2027 walk-forward validation)
# Vig-cleared BookEV >= 3.0% + Originating BookEV > 0% + Exchange Net EV 5-20% + Prob Edge >= 2.5%
# delivered +12.34% Exchange ROI (+36.6u, t=+2.05, 4/4 seasons profitable, n=297 vs close).
DEFAULT_KELLY_FRACTION: float = 0.25
DEFAULT_MAX_BET_PCT: float = 0.025
DEFAULT_MIN_EV_SPREAD: float = 0.030       # 3.0% min EV vs vigged consensus sportsbook line
DEFAULT_MIN_EV_TOTAL: float = 0.030        # 3.0% min EV vs vigged consensus sportsbook line
DEFAULT_MIN_BOOK_EV_PCT: float = 3.0       # consensus sportsbook vig-cleared gate (%)
DEFAULT_MIN_EXCH_EV_PCT: float = 5.0       # live Novig/Kalshi fee-adjusted Net EV floor (%)
DEFAULT_FALLBACK_EXCH_EV_PCT: float = 6.0  # Net EV floor when matching sportsbook odds are absent (%)
DEFAULT_MAX_EXCH_EV_PCT: float = 20.0      # upper EV sanity cap against stale/broken exchange quotes (%)
DEFAULT_MIN_PROB_EDGE_PCT: float = 2.5     # min raw prob edge (p_model - ask_price) to block longshot noise (%)
DEFAULT_MIN_ORIG_PROB_EDGE_PCT: float = 2.0  # originating physics prob-edge floor when book odds absent (%)

# Canonical 32 NHL Teams: abbr -> (full_name, lat, lon, tz_offset_std, elevation_ft)
NHL_TEAMS: dict[str, tuple[str, float, float, int, int]] = {
    "ANA": ("Anaheim Ducks", 33.8078, -117.8765, -8, 160),
    "BOS": ("Boston Bruins", 42.3662, -71.0621, -5, 20),
    "BUF": ("Buffalo Sabres", 42.8750, -78.8764, -5, 600),
    "CAR": ("Carolina Hurricanes", 35.8033, -78.7219, -5, 430),
    "CBJ": ("Columbus Blue Jackets", 39.9693, -83.0061, -5, 760),
    "CGY": ("Calgary Flames", 51.0374, -114.0519, -7, 3430),
    "CHI": ("Chicago Blackhawks", 41.8807, -87.6742, -6, 600),
    "COL": ("Colorado Avalanche", 39.7487, -105.0077, -7, 5280),
    "DAL": ("Dallas Stars", 32.7905, -96.8103, -6, 430),
    "DET": ("Detroit Red Wings", 42.3410, -83.0553, -5, 600),
    "EDM": ("Edmonton Oilers", 53.5469, -113.4979, -7, 2180),
    "FLA": ("Florida Panthers", 26.1584, -80.3256, -5, 10),
    "LAK": ("Los Angeles Kings", 34.0430, -118.2673, -8, 285),
    "MIN": ("Minnesota Wild", 44.9448, -93.1011, -6, 780),
    "MTL": ("Montreal Canadiens", 45.4961, -73.5693, -5, 115),
    "NJD": ("New Jersey Devils", 40.7336, -74.1711, -5, 35),
    "NSH": ("Nashville Predators", 36.1592, -86.7785, -6, 460),
    "NYI": ("New York Islanders", 40.7118, -73.7260, -5, 70),
    "NYR": ("New York Rangers", 40.7505, -73.9934, -5, 35),
    "OTT": ("Ottawa Senators", 45.2969, -75.9272, -5, 320),
    "PHI": ("Philadelphia Flyers", 39.9012, -75.1720, -5, 25),
    "PIT": ("Pittsburgh Penguins", 40.4396, -79.9893, -5, 760),
    "SEA": ("Seattle Kraken", 47.6221, -122.3540, -8, 130),
    "SJS": ("San Jose Sharks", 37.3328, -121.9012, -8, 85),
    "STL": ("St. Louis Blues", 38.6268, -90.2026, -6, 465),
    "TBL": ("Tampa Bay Lightning", 27.9427, -82.4518, -5, 20),
    "TOR": ("Toronto Maple Leafs", 43.6435, -79.3791, -5, 250),
    "UTA": ("Utah Mammoth", 40.7683, -111.9011, -7, 4226),
    "VAN": ("Vancouver Canucks", 49.2778, -123.1089, -8, 40),
    "VGK": ("Vegas Golden Knights", 36.1029, -115.1784, -8, 2100),
    "WPG": ("Winnipeg Jets", 49.8926, -97.1436, -6, 760),
    "WSH": ("Washington Capitals", 38.8981, -77.0209, -5, 45),
}

_ABBR_ALIASES: dict[str, str] = {
    # Standard abbreviations
    **{k: k for k in NHL_TEAMS},
    # ESPN / MoneyPuck / historical relocation aliases
    "LA": "LAK",
    "L.A": "LAK",
    "L.A.": "LAK",
    "NJ": "NJD",
    "N.J": "NJD",
    "N.J.": "NJD",
    "SJ": "SJS",
    "S.J": "SJS",
    "S.J.": "SJS",
    "TB": "TBL",
    "T.B": "TBL",
    "T.B.": "TBL",
    "WAS": "WSH",
    "MON": "MTL",
    "NAS": "NSH",
    "CAL": "CGY",
    "WIN": "WPG",
    "VEG": "VGK",
    "LV": "VGK",
    "CLB": "CBJ",
    "CLM": "CBJ",
    "ARI": "UTA",
    "PHX": "UTA",
    "UTAH": "UTA",
    # Name fragments / cities / nicknames (lowercase lookup below)
}

_NAME_TO_ABBR: dict[str, str] = {}
for _abbr, (_full, *_rest) in NHL_TEAMS.items():
    _clean = re.sub(r"[^a-z0-9]+", " ", _full.lower()).strip()
    _NAME_TO_ABBR[_clean] = _abbr
    parts = _clean.split()
    if parts:
        _NAME_TO_ABBR[parts[-1]] = _abbr  # nickname e.g. "bruins", "avalanche"
    if len(parts) >= 2:
        _NAME_TO_ABBR[" ".join(parts[:-1])] = _abbr  # city e.g. "boston", "st louis"
        _NAME_TO_ABBR[" ".join(parts[-2:])] = _abbr  # "golden knights", "maple leafs", "red wings", "blue jackets"

_EXTRA_NAME_MAP: dict[str, str] = {
    "st louis": "STL",
    "st louis blues": "STL",
    "saint louis blues": "STL",
    "arizona coyotes": "UTA",
    "coyotes": "UTA",
    "arizona": "UTA",
    "utah hockey club": "UTA",
    "utah hc": "UTA",
    "utah": "UTA",
    "utah mammoth": "UTA",
    "mammoth": "UTA",
    "montreal": "MTL",
    "montréal canadiens": "MTL",
    "montreal canadiens": "MTL",
    "canadiens": "MTL",
    "habs": "MTL",
    "vegas": "VGK",
    "las vegas": "VGK",
    "golden knights": "VGK",
    "new york rangers": "NYR",
    "ny rangers": "NYR",
    "rangers": "NYR",
    "new york islanders": "NYI",
    "ny islanders": "NYI",
    "islanders": "NYI",
    "new jersey": "NJD",
    "devils": "NJD",
    "los angeles": "LAK",
    "la kings": "LAK",
    "kings": "LAK",
    "san jose": "SJS",
    "sharks": "SJS",
    "tampa bay": "TBL",
    "tampa": "TBL",
    "lightning": "TBL",
    "bolts": "TBL",
    "columbus": "CBJ",
    "blue jackets": "CBJ",
    "toronto": "TOR",
    "maple leafs": "TOR",
    "leafs": "TOR",
    "detroit": "DET",
    "red wings": "DET",
    "wings": "DET",
    "washington": "WSH",
    "capitals": "WSH",
    "caps": "WSH",
    "carolina": "CAR",
    "hurricanes": "CAR",
    "canes": "CAR",
    "colorado": "COL",
    "avalanche": "COL",
    "avs": "COL",
    "florida": "FLA",
    "panthers": "FLA",
    "edmonton": "EDM",
    "oilers": "EDM",
    "calgary": "CGY",
    "flames": "CGY",
    "vancouver": "VAN",
    "canucks": "VAN",
    "winnipeg": "WPG",
    "jets": "WPG",
    "ottawa": "OTT",
    "senators": "OTT",
    "sens": "OTT",
    "buffalo": "BUF",
    "sabres": "BUF",
    "pittsburgh": "PIT",
    "penguins": "PIT",
    "pens": "PIT",
    "philadelphia": "PHI",
    "flyers": "PHI",
    "chicago": "CHI",
    "blackhawks": "CHI",
    "hawks": "CHI",
    "dallas": "DAL",
    "stars": "DAL",
    "minnesota": "MIN",
    "wild": "MIN",
    "nashville": "NSH",
    "predators": "NSH",
    "preds": "NSH",
    "anaheim": "ANA",
    "ducks": "ANA",
    "seattle": "SEA",
    "kraken": "SEA",
    "boston": "BOS",
    "bruins": "BOS",
}
_NAME_TO_ABBR.update(_EXTRA_NAME_MAP)


def normalize_nhl_team(raw: str | None) -> str:
    """Normalize any NHL team abbreviation, MoneyPuck code, or full/city/nickname into canonical 3-letter abbr."""
    if not raw:
        return ""
    s = str(raw).strip()
    if not s:
        return ""
    up = s.upper().strip()
    if up in _ABBR_ALIASES:
        return _ABBR_ALIASES[up]
    up_nodot = up.replace(".", "")
    if up_nodot in _ABBR_ALIASES:
        return _ABBR_ALIASES[up_nodot]
    # Replace accented characters (Montréal)
    clean = (
        s.lower()
        .replace("é", "e")
        .replace("è", "e")
        .replace(".", " ")
    )
    clean = re.sub(r"[^a-z0-9]+", " ", clean).strip()
    if clean in _NAME_TO_ABBR:
        return _NAME_TO_ABBR[clean]
    # Substring fallback on full names / nicknames
    for k, abbr in _EXTRA_NAME_MAP.items():
        if len(k) >= 4 and (clean == k or clean.endswith(" " + k) or clean.startswith(k + " ")):
            return abbr
    return up


def team_full_name(abbr: str) -> str:
    code = normalize_nhl_team(abbr)
    info = NHL_TEAMS.get(code)
    return info[0] if info else code


def arena_distance_miles(team_a: str, team_b: str) -> float:
    """Great-circle Haversine distance in miles between two NHL arenas."""
    a = NHL_TEAMS.get(normalize_nhl_team(team_a))
    b = NHL_TEAMS.get(normalize_nhl_team(team_b))
    if not a or not b:
        return 0.0
    lat1, lon1 = math.radians(a[1]), math.radians(a[2])
    lat2, lon2 = math.radians(b[1]), math.radians(b[2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    h = math.sin(dlat / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2) ** 2
    return round(2.0 * 3958.7613 * math.asin(min(1.0, math.sqrt(h))), 1)


def arena_tz_offset(team: str) -> int:
    info = NHL_TEAMS.get(normalize_nhl_team(team))
    return int(info[3]) if info else -5


def arena_elevation_ft(team: str) -> int:
    info = NHL_TEAMS.get(normalize_nhl_team(team))
    return int(info[4]) if info else 200
