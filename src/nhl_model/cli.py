"""CLI entrypoint for `nhl-model` (backtest, live slate prediction, and dashboard build)."""

from __future__ import annotations

import argparse
import json

from nhl_model.backtest.walk_forward import run_walk_forward_backtest
from nhl_model.dashboard import build_nhl_dashboard_html
from nhl_model.predict import build_live_nhl_slate


def main() -> int:
    parser = argparse.ArgumentParser(description="NHL Spreads & Totals Quantitative Betting Model CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_bt = sub.add_parser("backtest", help="Run strict walk-forward backtest across 2024-2027.")
    p_bt.add_argument("--no-save", action="store_true")

    p_live = sub.add_parser("predict", help="Build live NHL slate & dashboard HTML.")
    p_live.add_argument("--date", type=str, default=None)
    p_live.add_argument("--out", type=str, default=None)
    p_live.add_argument("--skip-refresh", action="store_true")

    args = parser.parse_args()
    if args.cmd == "backtest":
        res = run_walk_forward_backtest(save_artifact=not args.no_save)
        print(json.dumps(res["calibration"], indent=2))
        return 0
    if args.cmd == "predict":
        payload = build_live_nhl_slate(date_str=args.date, refresh_current=not args.skip_refresh)
        out_p = build_nhl_dashboard_html(payload, out_path=args.out)
        print(f"Built {out_p} | games={payload['n_games']} goalies_confirmed={payload['n_goalies_confirmed']} kalshi={payload['n_kalshi_matched']} novig={payload['n_novig_matched']}")
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
