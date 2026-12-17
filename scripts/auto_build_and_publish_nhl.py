#!/usr/bin/env python3
"""Build today's NHL Spreads & Totals dashboard and publish atomically to Edge Desk on Railway."""

from __future__ import annotations

import argparse
from datetime import datetime
import os
from pathlib import Path
import sys
import time
from zoneinfo import ZoneInfo

import requests

from nhl_model.config import CURRENT_SEASON, DASHBOARDS_DIR, DEFAULT_SEASONS
from nhl_model.dashboard import build_nhl_dashboard_html
from nhl_model.data.loader import load_goalie_boxscores, load_moneypuck_team_games, load_schedules, load_team_boxscores
from nhl_model.data.odds_loader import fetch_season_odds
from nhl_model.predict import build_live_nhl_slate

ET_TZ = ZoneInfo("America/New_York")


def _publish_html(html_path: Path, publish_url: str, publish_token: str) -> dict:
    endpoint = f"{publish_url.rstrip('/')}/api/nhl/publish"
    html_bytes = html_path.read_bytes()
    headers = {
        "Content-Type": "text/html; charset=utf-8",
        "X-NHL-Publish-Token": publish_token,
        "X-NFL-Publish-Token": publish_token,
    }
    last_err: Exception | None = None
    for attempt in range(1, 4):
        try:
            resp = requests.post(endpoint, data=html_bytes, headers=headers, timeout=60)
            if resp.status_code == 200:
                body = resp.json()
                if not body.get("published"):
                    raise RuntimeError(f"Unexpected publish response: {body}")
                return body
            raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:300]}")
        except Exception as exc:
            last_err = exc
            if attempt < 3:
                time.sleep(attempt * 5)
    raise RuntimeError(f"Failed to publish NHL dashboard: {last_err}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Build and publish today's NHL dashboard to Railway.")
    parser.add_argument("--date", type=str, default=None)
    parser.add_argument("--skip-refresh", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--out", type=str, default=str(DASHBOARDS_DIR / "nhl_dashboard.html"))
    args = parser.parse_args()

    t0 = time.monotonic()
    target_date = args.date or datetime.now(ET_TZ).strftime("%Y-%m-%d")
    refresh_cur = not args.skip_refresh

    if refresh_cur:
        try:
            sched = load_schedules([CURRENT_SEASON], refresh_current=True)
            fetch_season_odds(CURRENT_SEASON, sched, max_workers=24)
        except Exception as exc:
            print(f"[nhl-auto] Incremental current-season odds warning: {exc}", flush=True)

    load_schedules(DEFAULT_SEASONS, refresh_current=False)
    load_team_boxscores(DEFAULT_SEASONS, refresh_current=False)
    load_goalie_boxscores(DEFAULT_SEASONS, refresh_current=False)
    load_moneypuck_team_games(DEFAULT_SEASONS)

    payload = build_live_nhl_slate(date_str=target_date, refresh_current=refresh_cur)
    out_path = build_nhl_dashboard_html(payload, out_path=args.out)
    print(
        f"[nhl-auto] Built {out_path.name} in {time.monotonic() - t0:.1f}s | "
        f"date={target_date} games={payload['n_games']} confirmed_goalies={payload['n_goalies_confirmed']} "
        f"kalshi={payload['n_kalshi_matched']} novig={payload['n_novig_matched']}",
        flush=True,
    )
    if args.dry_run:
        return 0

    publish_url = (
        os.getenv("NHL_PUBLISH_URL")
        or os.getenv("NFL_PUBLISH_URL")
        or "https://nba-prop-model-production.up.railway.app"
    ).strip()
    publish_token = (os.getenv("NHL_PUBLISH_TOKEN") or os.getenv("NFL_PUBLISH_TOKEN") or "").strip()
    if not publish_token:
        print("[nhl-auto] ERROR: NHL_PUBLISH_TOKEN / NFL_PUBLISH_TOKEN not set", file=sys.stderr)
        return 2
    res = _publish_html(out_path, publish_url, publish_token)
    print(f"[nhl-auto] PUBLISHED -> {res}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
