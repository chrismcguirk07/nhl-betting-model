"""Standalone dark-mode NHL Spreads & Totals HTML Dashboard Builder (with Edge Desk EMBEDDED_PAYLOAD)."""

from __future__ import annotations

import html as _html
import json
from pathlib import Path
from typing import Any

from nhl_model.config import DASHBOARDS_DIR


def build_nhl_dashboard_html(
    payload: dict[str, Any],
    *,
    out_path: str | Path | None = None,
) -> Path:
    """Render standalone NHL Spreads & Totals HTML containing `window.EMBEDDED_PAYLOAD` for Edge Desk."""
    target = Path(out_path) if out_path else (DASHBOARDS_DIR / "nhl_dashboard.html")
    target.parent.mkdir(parents=True, exist_ok=True)
    payload_json = json.dumps(payload, separators=(",", ":")).replace("</", "<\\/")
    sdate = _html.escape(str(payload.get("slate_date") or ""))

    html_text = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>NHL Edge Desk — Spreads &amp; Totals ({sdate})</title>
  <style>
    body {{ margin:0; background:#090B0E; color:#F3F4F6; font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif; }}
    .wrap {{ max-width:1040px; margin:0 auto; padding:18px 14px 48px; }}
    .hdr {{ display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:10px; border-bottom:1px solid #1E2530; padding-bottom:12px; margin-bottom:16px; }}
    .nav a {{ color:#94A3B8; text-decoration:none; margin-right:10px; font-weight:700; font-size:13px; }}
    .nav a.active {{ color:#38BDF8; }}
    .card {{ background:#11151B; border:1px solid #1E2530; border-radius:12px; padding:14px; margin-bottom:12px; }}
    .row {{ display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px; }}
    .muted {{ color:#94A3B8; font-size:12px; }}
    .badge {{ display:inline-block; padding:2px 8px; border-radius:999px; font-size:11px; font-weight:800; }}
    .b-play {{ background:rgba(34,197,94,0.18); color:#4ADE80; }}
    .b-wait {{ background:rgba(245,158,11,0.18); color:#FBBF24; }}
    .b-lean {{ background:rgba(56,189,248,0.16); color:#7DD3FC; }}
    .b-pass {{ background:#1E293B; color:#94A3B8; }}
    .grid2 {{ display:grid; grid-template-columns:1fr 1fr; gap:10px; margin-top:10px; }}
    .sub {{ background:#0B0E13; border:1px solid #1E2530; border-radius:8px; padding:10px; }}
    @media (max-width:720px) {{ .grid2 {{ grid-template-columns:1fr; }} }}
  </style>
</head>
<body>
  <div class="wrap">
    <div class="hdr">
      <div>
        <div style="font-size:11px;font-weight:800;letter-spacing:0.08em;color:#38BDF8;text-transform:uppercase;">NHL Spreads &amp; Totals Model</div>
        <h1 style="margin:3px 0 0;font-size:20px;">NHL Edge Desk &middot; {sdate}</h1>
      </div>
      <div class="nav">
        <a href="/summary">Summary</a>
        <a href="/nba">NBA</a>
        <a href="/nfl">NFL</a>
        <a href="/cbb">CBB</a>
        <a href="/nhl" class="active">NHL</a>
        <a href="/ufc">UFC</a>
        <a href="/postmortem">Recap</a>
      </div>
    </div>
    <div id="root"></div>
  </div>
  <script>
    const EMBEDDED_PAYLOAD = {payload_json};
    window.EMBEDDED_PAYLOAD = EMBEDDED_PAYLOAD;
    (function() {{
      const root = document.getElementById("root");
      const games = EMBEDDED_PAYLOAD.games || [];
      if (!games.length) {{
        root.innerHTML = '<div class="card muted">No NHL games scheduled for ' + (EMBEDDED_PAYLOAD.slate_date || '') + '.</div>';
        return;
      }}
      const badgeCls = (t) => (t === 'STRONG' || t === 'PLAY') ? 'b-play' : (t === 'WAIT_GOALIE' ? 'b-wait' : (t === 'LEAN' ? 'b-lean' : 'b-pass'));
      root.innerHTML = games.map((g) => {{
        const sp = g.spread_rec || {{}};
        const tot = g.total_rec || {{}};
        const gl = g.goalies || {{}};
        const m = g.model || {{}};
        return '<div class="card">'
          + '<div class="row"><strong>' + g.matchup + '</strong>'
          + '<span class="muted">Goalies: ' + (gl.away_goalie_name || 'TBD') + ' (' + (gl.away_goalie_status || '?') + ') @ ' + (gl.home_goalie_name || 'TBD') + ' (' + (gl.home_goalie_status || '?') + ')</span></div>'
          + '<div class="muted" style="margin-top:4px;">Model: ' + g.away_abbr + ' ' + m.exp_away_goals + ' – ' + m.exp_home_goals + ' ' + g.home_abbr + ' (Total ' + m.exp_total + ' · OT ' + Math.round((m.p_ot || 0) * 100) + '%)</div>'
          + '<div class="grid2">'
          + '<div class="sub"><div class="row"><strong>Puck Line: ' + (sp.label || '') + '</strong><span class="badge ' + badgeCls(sp.tier) + '">' + (sp.tier || 'PASS') + ' (' + (sp.best_ev_pct > 0 ? '+' : '') + (sp.best_ev_pct || 0) + '% EV)</span></div>'
          + '<div class="muted" style="margin-top:6px;line-height:1.45;">' + (sp.why || '') + '</div></div>'
          + '<div class="sub"><div class="row"><strong>Total: ' + (tot.label || '') + '</strong><span class="badge ' + badgeCls(tot.tier) + '">' + (tot.tier || 'PASS') + ' (' + (tot.best_ev_pct > 0 ? '+' : '') + (tot.best_ev_pct || 0) + '% EV)</span></div>'
          + '<div class="muted" style="margin-top:6px;line-height:1.45;">' + (tot.why || '') + '</div></div>'
          + '</div></div>';
      }}).join('');
    }})();
  </script>
</body>
</html>
"""
    tmp = target.with_suffix(".html.tmp")
    tmp.write_text(html_text, encoding="utf-8")
    tmp.replace(target)
    return target
