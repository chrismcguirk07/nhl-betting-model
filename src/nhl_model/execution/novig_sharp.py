"""Live Novig V3 Exchange (`NHL`) Spreads (Puck Line) & Totals order-book fetcher & matcher."""

from __future__ import annotations

import base64
import hashlib
import os
import re
import time
from typing import Any
from urllib.parse import quote

import requests

from nhl_model.config import normalize_nhl_team
from nhl_model.models.pricing import (
    ev_at_exchange_price,
    fractional_kelly,
    prob_to_american,
    spread_probs_for_line,
    total_probs_for_line,
)

NOVIG_V3_BASE = os.getenv("NOVIG_HOST", "https://api.novig.com").rstrip("/")
NOVIG_TAKER_FEE_RATE = 0.03


def _novig_v3_configured() -> bool:
    return bool(os.getenv("NOVIG_KEY_ID", "").strip() and os.getenv("NOVIG_PRIVATE_KEY", "").strip())


def _load_novig_v3_private_key() -> Any | None:
    from cryptography.hazmat.primitives.asymmetric import ed25519
    from cryptography.hazmat.primitives.serialization import load_der_private_key, load_pem_private_key

    raw = os.getenv("NOVIG_PRIVATE_KEY", "").strip()
    if not raw:
        return None
    s = raw.replace("\\r\\n", "\n").replace("\\n", "\n").strip()
    if "-----BEGIN" in s:
        if "\n" not in s:
            m = re.match(r"(-----BEGIN [A-Z0-9 ]+-----)\s*(.*?)\s*(-----END [A-Z0-9 ]+-----)", s)
            if m:
                body = re.sub(r"\s+", "", m.group(2))
                lines = [body[i : i + 64] for i in range(0, len(body), 64)]
                s = m.group(1) + "\n" + "\n".join(lines) + "\n" + m.group(3) + "\n"
        return load_pem_private_key(s.encode("utf-8"), password=None)
    der = base64.b64decode(re.sub(r"\s+", "", s))
    try:
        return load_der_private_key(der, password=None)
    except Exception:
        if len(der) == 32:
            return ed25519.Ed25519PrivateKey.from_private_bytes(der)
        raise


def _novig_v3_get(path: str, params: dict[str, Any] | None = None, timeout: int = 12) -> dict[str, Any]:
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.asymmetric import ec, ed25519

    if not _novig_v3_configured():
        return {}
    key_id = os.getenv("NOVIG_KEY_ID", "").strip()
    try:
        priv = _load_novig_v3_private_key()
        if priv is None:
            return {}
        pairs = sorted(
            (quote(str(k), safe="-._~"), quote(str(v), safe="-._~"))
            for k, v in (params or {}).items()
            if v is not None and v != ""
        )
        query = "&".join(f"{k}={v}" for k, v in pairs)
        ts = str(int(time.time() * 1000))
        digest = hashlib.sha256(b"").hexdigest()
        canonical = "\n".join(["NOVIG-V3", ts, "GET", path, query, digest]).encode("utf-8")
        if isinstance(priv, ed25519.Ed25519PrivateKey):
            sig = priv.sign(canonical)
        elif isinstance(priv, ec.EllipticCurvePrivateKey):
            sig = priv.sign(canonical, ec.ECDSA(hashes.SHA256()))
        else:
            return {}
        url = f"{NOVIG_V3_BASE}{path}" + (f"?{query}" if query else "")
        headers = {
            "Novig-Key-Id": key_id,
            "Novig-Timestamp": ts,
            "Novig-Signature": base64.b64encode(sig).decode("ascii"),
            "Accept": "application/json",
        }
        r = requests.get(url, headers=headers, timeout=timeout)
        if r.status_code != 200:
            return {}
        body = r.json()
        return body if isinstance(body, dict) else {}
    except Exception:
        return {}


def fetch_novig_nhl_markets(*, max_pages: int = 8) -> dict[str, list[dict[str, Any]]]:
    """Fetch live Novig V3 `NHL` Spread & Total order books (gracefully empty if keys not set)."""
    if not _novig_v3_configured():
        return {"spread": [], "total": []}

    event_teams: dict[str, tuple[str, str]] = {}
    cur: str | None = None
    for _ in range(max_pages):
        res = _novig_v3_get("/v3/catalog/participants", {"league": "NHL", "limit": 200, "after": cur})
        items = res.get("items") or []
        if not items:
            break
        for it in items:
            eid = str(it.get("eventId") or "")
            local: dict[str, str] = {}
            for c in it.get("competitors") or []:
                cid = str(c.get("competitorId") or "")
                abbr = normalize_nhl_team(str(c.get("symbol") or c.get("shortName") or c.get("name") or ""))
                if cid and abbr:
                    local[cid] = abbr
            away = local.get(str(it.get("awayCompetitorId") or ""), "")
            home = local.get(str(it.get("homeCompetitorId") or ""), "")
            if eid and away and home:
                event_teams[eid] = (away, home)
        cur = res.get("next")
        if not cur:
            break

    consensus_ids: set[str] = set()
    cur = None
    for _ in range(max_pages):
        res = _novig_v3_get("/v3/catalog/consensus", {"league": "NHL", "limit": 200, "after": cur})
        items = res.get("items") or []
        if not items:
            break
        for it in items:
            mid = str(it.get("marketId") or "")
            if mid:
                consensus_ids.add(mid)
        cur = res.get("next")
        if not cur:
            break

    out: dict[str, list[dict[str, Any]]] = {"spread": [], "total": []}
    for mt, bucket in (("SPREAD", "spread"), ("TOTAL", "total")):
        cur = None
        for _ in range(max_pages):
            res = _novig_v3_get("/v3/catalog/markets", {"league": "NHL", "marketType": mt, "limit": 200, "after": cur})
            items = res.get("items") or []
            if not items:
                break
            for m in items:
                if str(m.get("status") or "").upper() != "OPEN":
                    continue
                eid = str(m.get("eventId") or "")
                teams = event_teams.get(eid)
                if not teams:
                    continue
                mid = str(m.get("marketId") or "")
                outs = m.get("outcomes") or []
                if len(outs) < 2:
                    continue
                sides: list[dict[str, Any]] = []
                for idx, o in enumerate(outs[:2]):
                    opp = outs[1 - idx]
                    opp_bid = opp.get("bid") or {}
                    ask_p = round(1.0 - float(opp_bid["price"]), 4) if opp_bid.get("price") is not None else None
                    if ask_p is None or ask_p <= 0.02 or ask_p >= 0.98:
                        continue
                    sides.append(
                        {
                            "outcome_id": str(o.get("outcomeId") or ""),
                            "description": str(o.get("description") or o.get("name") or ""),
                            "ask_price": ask_p,
                            "liquidity": float(opp_bid.get("size") or opp_bid.get("qty") or 0.0),
                        }
                    )
                if sides:
                    out[bucket].append(
                        {
                            "market_id": mid,
                            "event_id": eid,
                            "away_team": teams[0],
                            "home_team": teams[1],
                            "is_main": mid in consensus_ids,
                            "description": str(m.get("description") or ""),
                            "sides": sides,
                        }
                    )
            cur = res.get("next")
            if not cur:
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


def match_novig_markets_to_game(
    game: dict[str, Any],
    novig_markets: dict[str, list[dict[str, Any]]],
    *,
    lam_home_reg: float,
    lam_away_reg: float,
    en_prob_1goal: float,
    anchored_spread_logit_delta: float = 0.0,
    anchored_over_logit_delta: float = 0.0,
) -> dict[str, Any]:
    """Match & fee-adjust Novig V3 NHL puck-line spread and total order books using log-odds calibration."""
    away = normalize_nhl_team(game.get("away_team"))
    home = normalize_nhl_team(game.get("home_team"))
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

    spread_quotes: list[dict[str, Any]] = []
    total_quotes: list[dict[str, Any]] = []

    for m in novig_markets.get("spread") or []:
        if m.get("away_team") != away or m.get("home_team") != home:
            continue
        for s in m.get("sides") or []:
            desc = str(s.get("description") or "")
            mm = re.search(r"([+-]\d+(?:\.\d+)?)", desc)
            if not mm:
                continue
            line_signed = float(mm.group(1))
            if abs(line_signed) not in {1.5, 2.5}:
                continue
            team_part = desc[: mm.start()].strip()
            pick_team = normalize_nhl_team(team_part)
            if pick_team not in {away, home}:
                continue
            home_sp = line_signed if pick_team == home else -line_signed
            is_main = (abs(line_signed) == 1.5) and (mkt_hs_f is None or abs(home_sp - mkt_hs_f) < 0.01)
            p_h, p_a, p_push = spread_probs_for_line(lam_home_reg, lam_away_reg, home_sp, en_prob_1goal=en_prob_1goal)
            shift_w = 1.0 if is_main else 0.0
            p_h_adj = _sigmoid(_logit(p_h) + shift_w * anchored_spread_logit_delta)
            p_side = p_h_adj if pick_team == home else (1.0 - p_h_adj)
            ask_p = float(s["ask_price"])
            ev = ev_at_exchange_price(p_side, ask_p, prob_push=p_push, fee_rate=NOVIG_TAKER_FEE_RATE, fee_mode="novig")
            odds_eq = prob_to_american(ask_p)
            spread_quotes.append(
                {
                    "venue": "Novig",
                    "market_id": m["market_id"],
                    "outcome_id": s["outcome_id"],
                    "label": f"{pick_team} {line_signed:+g}",
                    "team": pick_team,
                    "line": line_signed,
                    "is_main_line": is_main,
                    "ask_price": round(ask_p, 4),
                    "american_odds": odds_eq,
                    "model_prob": round(p_side, 4),
                    "ev_pct": round(ev * 100.0, 2),
                    "kelly_pct": round(fractional_kelly(p_side, odds_eq) * 100.0, 2),
                }
            )

    for m in novig_markets.get("total") or []:
        if m.get("away_team") != away or m.get("home_team") != home:
            continue
        for s in m.get("sides") or []:
            desc = str(s.get("description") or "").upper()
            mm = re.search(r"\b(OVER|UNDER|O|U)\s*(\d+(?:\.\d+)?)", desc)
            if not mm:
                continue
            dir_side = "OVER" if mm.group(1) in {"OVER", "O"} else "UNDER"
            strike = float(mm.group(2))
            if strike < 4.5 or strike > 8.5:
                continue
            is_main = (mkt_tl_f is not None and abs(strike - mkt_tl_f) <= 0.51) or (mkt_tl_f is None and strike in {5.5, 6.0, 6.5})
            p_ov, p_un, p_push = total_probs_for_line(lam_home_reg, lam_away_reg, strike, en_prob_1goal=en_prob_1goal)
            non_push = max(0.70, 1.0 - p_push)
            shift_w = 1.0 if (mkt_tl_f is not None and abs(strike - mkt_tl_f) < 0.01) else (0.5 if is_main else 0.0)
            p_ov_cond = _sigmoid(_logit(p_ov / non_push) + shift_w * anchored_over_logit_delta)
            p_side = (p_ov_cond * non_push) if dir_side == "OVER" else ((1.0 - p_ov_cond) * non_push)
            ask_p = float(s["ask_price"])
            ev = ev_at_exchange_price(p_side, ask_p, prob_push=p_push, fee_rate=NOVIG_TAKER_FEE_RATE, fee_mode="novig")
            odds_eq = prob_to_american(ask_p)
            total_quotes.append(
                {
                    "venue": "Novig",
                    "market_id": m["market_id"],
                    "outcome_id": s["outcome_id"],
                    "label": f"{dir_side} {strike:g}",
                    "direction": dir_side,
                    "line": strike,
                    "is_main_line": is_main,
                    "ask_price": round(ask_p, 4),
                    "american_odds": odds_eq,
                    "model_prob": round(p_side, 4),
                    "ev_pct": round(ev * 100.0, 2),
                    "kelly_pct": round(fractional_kelly(p_side, odds_eq, prob_push=p_push) * 100.0, 2),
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
