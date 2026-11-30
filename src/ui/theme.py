"""Premium sports broadcasting theme, CSS, stadium hero, and countdown components."""

import base64
import html
from pathlib import Path
from urllib.parse import quote
import streamlit as st
import streamlit.components.v1 as components

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
STADIUM_IMAGE_PATH = PROJECT_ROOT / "assets" / "stadium_hero.png"

COLORS = {
    "navy": "#08111F",
    "slate": "#17263D",
    "slate_dark": "#0F1B2E",
    "green": "#22C55E",
    "blue": "#38BDF8",
    "gold": "#F5C451",
    "red": "#F04452",
    "white": "#F8FAFC",
    "muted": "#94A3B8",
}


def inject_custom_css() -> None:
    """Apply ESPN / modern football broadcasting color palette and clean layout CSS."""
    st.markdown(
        """
        <style>
        .stApp {
            background-color: #08111F;
            color: #F8FAFC;
        }
        [data-testid="stSidebar"] {
            background-color: #0C1729;
            border-right: 1px solid rgba(148, 163, 184, 0.16);
        }
        .block-container {
            padding-top: 1.4rem;
            padding-bottom: 2.5rem;
            max-width: 1320px;
        }
        #MainMenu {visibility: hidden;}
        footer {visibility: hidden;}

        /* Sidebar brand */
        .brand-box {
            display: flex;
            align-items: center;
            gap: 0.75rem;
            padding: 0.75rem 0.85rem;
            margin-bottom: 0.9rem;
            background: #17263D;
            border: 1px solid rgba(245, 196, 81, 0.35);
            border-radius: 8px;
        }
        .brand-title {
            font-size: 0.98rem;
            font-weight: 800;
            letter-spacing: 0.08em;
            color: #F8FAFC;
            line-height: 1.15;
        }
        .brand-sub {
            font-size: 0.7rem;
            color: #F5C451;
            font-weight: 700;
            letter-spacing: 0.08em;
            text-transform: uppercase;
        }

        /* Sidebar navigation */
        [data-testid="stSidebar"] div[role="radiogroup"] {
            gap: 0.28rem;
        }
        [data-testid="stSidebar"] div[role="radiogroup"] > label {
            background: transparent;
            border: 1px solid transparent;
            border-radius: 8px;
            padding: 0.52rem 0.75rem;
            transition: background-color 0.16s ease, border-color 0.16s ease;
            cursor: pointer;
        }
        [data-testid="stSidebar"] div[role="radiogroup"] > label:hover {
            background: #17263D;
            border-color: rgba(148, 163, 184, 0.2);
        }
        [data-testid="stSidebar"] div[role="radiogroup"] > label[data-checked="true"],
        [data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) {
            background: rgba(245, 196, 81, 0.12);
            border-color: rgba(245, 196, 81, 0.55);
        }

        /* Compact broadcast page header (non-dashboard pages) */
        .page-header {
            background: #17263D;
            border: 1px solid rgba(148, 163, 184, 0.18);
            border-left: 4px solid #F5C451;
            border-radius: 8px;
            padding: 1.05rem 1.35rem;
            margin-bottom: 1.15rem;
            display: flex;
            align-items: center;
            justify-content: space-between;
            flex-wrap: wrap;
            gap: 0.75rem;
        }
        .page-title {
            font-size: 1.55rem;
            font-weight: 800;
            letter-spacing: 0.02em;
            color: #F8FAFC;
            margin: 0;
        }
        .page-subtitle {
            font-size: 0.9rem;
            color: #94A3B8;
            margin-top: 0.2rem;
        }
        .gold-pill {
            display: inline-flex;
            align-items: center;
            gap: 0.45rem;
            padding: 0.35rem 0.8rem;
            border-radius: 6px;
            background: rgba(245, 196, 81, 0.12);
            border: 1px solid rgba(245, 196, 81, 0.45);
            color: #F5C451;
            font-size: 0.78rem;
            font-weight: 700;
            letter-spacing: 0.05em;
            text-transform: uppercase;
        }
        .live-pill {
            display: inline-flex;
            align-items: center;
            gap: 0.4rem;
            padding: 0.25rem 0.65rem;
            border-radius: 4px;
            background: rgba(240, 68, 82, 0.16);
            border: 1px solid #F04452;
            color: #F04452;
            font-size: 0.74rem;
            font-weight: 800;
            letter-spacing: 0.08em;
            text-transform: uppercase;
        }
        .blue-pill {
            display: inline-flex;
            align-items: center;
            gap: 0.4rem;
            padding: 0.25rem 0.65rem;
            border-radius: 4px;
            background: rgba(56, 189, 248, 0.14);
            border: 1px solid rgba(56, 189, 248, 0.45);
            color: #38BDF8;
            font-size: 0.74rem;
            font-weight: 700;
            letter-spacing: 0.05em;
            text-transform: uppercase;
        }

        /* KPI cards */
        .kpi-card {
            background: #17263D;
            border: 1px solid rgba(148, 163, 184, 0.18);
            border-top: 3px solid #38BDF8;
            border-radius: 8px;
            padding: 0.95rem 1.1rem;
            box-shadow: 0 4px 14px rgba(0, 0, 0, 0.25);
            transition: border-color 0.16s ease, transform 0.16s ease;
            height: 100%;
        }
        .kpi-card.gold-top { border-top-color: #F5C451; }
        .kpi-card.green-top { border-top-color: #22C55E; }
        .kpi-card:hover {
            border-color: rgba(245, 196, 81, 0.45);
            transform: translateY(-2px);
        }
        .kpi-label {
            font-size: 0.72rem;
            text-transform: uppercase;
            letter-spacing: 0.07em;
            color: #94A3B8;
            font-weight: 700;
            margin-bottom: 0.3rem;
        }
        .kpi-value {
            font-size: 1.62rem;
            font-weight: 800;
            color: #F8FAFC;
            line-height: 1.15;
        }
        .kpi-delta {
            font-size: 0.76rem;
            color: #38BDF8;
            margin-top: 0.3rem;
            font-weight: 600;
        }

        /* Broadcast panel */
        .panel-card {
            background: #17263D;
            border: 1px solid rgba(148, 163, 184, 0.18);
            border-radius: 8px;
            padding: 1.15rem 1.3rem;
            box-shadow: 0 6px 20px rgba(0, 0, 0, 0.25);
            margin-bottom: 1rem;
        }
        .panel-card.featured {
            border: 1px solid rgba(245, 196, 81, 0.45);
            border-top: 3px solid #F5C451;
        }
        .section-heading {
            font-size: 1rem;
            font-weight: 800;
            letter-spacing: 0.03em;
            text-transform: uppercase;
            color: #F8FAFC;
            margin-bottom: 0.75rem;
            display: flex;
            align-items: center;
            gap: 0.5rem;
        }

        /* Team showcase */
        .team-showcase {
            background: #0F1B2E;
            border: 1px solid rgba(148, 163, 184, 0.18);
            border-radius: 8px;
            padding: 1.05rem;
            text-align: center;
        }
        .team-role {
            font-size: 0.7rem;
            letter-spacing: 0.09em;
            text-transform: uppercase;
            color: #94A3B8;
            font-weight: 700;
            margin-bottom: 0.45rem;
        }
        .team-name {
            font-size: 1.15rem;
            font-weight: 800;
            color: #F8FAFC;
            margin-top: 0.45rem;
        }
        .team-meta {
            font-size: 0.78rem;
            color: #94A3B8;
            margin-top: 0.15rem;
        }

        /* Outcome cards */
        .outcome-card {
            background: #0F1B2E;
            border: 1px solid rgba(148, 163, 184, 0.2);
            border-radius: 8px;
            padding: 0.9rem 1rem;
            text-align: center;
        }
        .outcome-card.winner {
            background: rgba(34, 197, 94, 0.1);
            border: 1.5px solid #22C55E;
        }
        .outcome-title {
            font-size: 0.74rem;
            font-weight: 700;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            color: #94A3B8;
        }
        .outcome-pct {
            font-size: 1.72rem;
            font-weight: 800;
            margin: 0.2rem 0;
        }
        .outcome-tag {
            display: inline-block;
            font-size: 0.68rem;
            font-weight: 800;
            padding: 0.16rem 0.5rem;
            border-radius: 4px;
            background: rgba(34, 197, 94, 0.22);
            color: #22C55E;
            text-transform: uppercase;
            letter-spacing: 0.05em;
        }

        /* Probability bars */
        .prob-row { margin-bottom: 0.8rem; }
        .prob-header {
            display: flex;
            justify-content: space-between;
            font-size: 0.86rem;
            font-weight: 700;
            margin-bottom: 0.28rem;
        }
        .prob-track {
            width: 100%;
            height: 10px;
            background: #08111F;
            border-radius: 4px;
            overflow: hidden;
            border: 1px solid rgba(148, 163, 184, 0.15);
        }
        .prob-fill { height: 100%; }

        /* Comparison bars */
        .cmp-row { margin-bottom: 0.8rem; }
        .cmp-labels {
            display: flex;
            justify-content: space-between;
            font-size: 0.82rem;
            font-weight: 700;
            margin-bottom: 0.28rem;
        }
        .cmp-bars {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 6px;
            align-items: center;
        }
        .cmp-left-track {
            display: flex;
            justify-content: flex-end;
            background: #08111F;
            height: 8px;
            border-radius: 4px 0 0 4px;
            overflow: hidden;
        }
        .cmp-right-track {
            display: flex;
            justify-content: flex-start;
            background: #08111F;
            height: 8px;
            border-radius: 0 4px 4px 0;
            overflow: hidden;
        }

        /* Form pills */
        .form-strip {
            display: inline-flex;
            gap: 0.28rem;
            align-items: center;
            justify-content: center;
            margin-top: 0.4rem;
        }
        .form-pill {
            display: inline-flex;
            align-items: center;
            justify-content: center;
            width: 24px;
            height: 24px;
            border-radius: 4px;
            font-size: 0.72rem;
            font-weight: 800;
        }
        .pill-W { background: #22C55E; color: #052E16; }
        .pill-D { background: #F5C451; color: #422006; }
        .pill-L { background: #F04452; color: #FFF1F2; }

        /* Broadcast match card */
        .broadcast-card {
            background: #17263D;
            border: 1px solid rgba(148, 163, 184, 0.2);
            border-radius: 8px;
            padding: 1rem 1.2rem;
            margin-bottom: 0.75rem;
        }
        .broadcast-card.live {
            border-left: 4px solid #F04452;
        }
        .score-big {
            font-size: 2.15rem;
            font-weight: 900;
            color: #F8FAFC;
            letter-spacing: 0.06em;
            line-height: 1;
        }

        /* Primary CTA */
        .stButton > button[kind="primary"] {
            background-color: #22C55E;
            color: #052E16;
            font-weight: 800;
            letter-spacing: 0.06em;
            text-transform: uppercase;
            border: none;
            border-radius: 6px;
            padding: 0.6rem 1.2rem;
            transition: background-color 0.16s ease, transform 0.14s ease;
        }
        .stButton > button[kind="primary"]:hover {
            background-color: #16A34A;
            color: #FFFFFF;
            transform: translateY(-1px);
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def fallback_crest_data_uri(team_name: str, tla: str | None = None) -> str:
    """Create a crisp SVG shield data URI for clubs without an external crest URL."""
    code = (tla or team_name[:3]).upper()[:3]
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="72" height="72" viewBox="0 0 72 72">'
        f'<rect x="4" y="4" width="64" height="64" rx="10" fill="#0F1B2E" stroke="#F5C451" stroke-width="2.5"/>'
        f'<text x="36" y="42" text-anchor="middle" font-family="Arial,sans-serif" '
        f'font-size="18" font-weight="800" fill="#F8FAFC">{html.escape(code)}</text>'
        f"</svg>"
    )
    return f"data:image/svg+xml;utf8,{quote(svg)}"


@st.cache_data(show_spinner=False)
def _get_stadium_bg_css() -> str:
    """Return CSS background declaration using local stadium_hero.png if available."""
    if STADIUM_IMAGE_PATH.exists():
        b64 = base64.b64encode(STADIUM_IMAGE_PATH.read_bytes()).decode("ascii")
        return (
            "background-image: linear-gradient(95deg, rgba(8,17,31,0.92) 0%, "
            "rgba(8,17,31,0.68) 52%, rgba(8,17,31,0.90) 100%), "
            f"url('data:image/png;base64,{b64}'); "
            "background-size: cover; background-position: center;"
        )
    return "background: linear-gradient(110deg, #08111F 0%, #17263D 100%);"


def render_stadium_hero(badge_text: str, emblem_url: str) -> None:
    """Render the Dashboard-only panoramic night stadium hero banner."""
    bg_css = _get_stadium_bg_css()
    st.markdown(
        f"""
        <div style="{bg_css} border: 1px solid rgba(245, 196, 81, 0.35); border-radius: 10px;
                    padding: 2.1rem 2rem; margin-bottom: 1.25rem;
                    box-shadow: 0 12px 32px rgba(0, 0, 0, 0.42);">
            <div style="display:flex;justify-content:space-between;align-items:flex-start;flex-wrap:wrap;gap:1rem;">
                <div>
                    <div style="display:inline-flex;align-items:center;gap:0.55rem;margin-bottom:0.65rem;">
                        <img src="{html.escape(emblem_url)}" width="28" height="28" style="object-fit:contain;" />
                        <span style="font-size:0.75rem;font-weight:800;letter-spacing:0.16em;color:#F5C451;text-transform:uppercase;">
                            Broadcast Match Intelligence
                        </span>
                    </div>
                    <div style="font-size:2.35rem;font-weight:900;letter-spacing:0.04em;color:#F8FAFC;line-height:1.05;">
                        LA LIGA<br/>FOOTBALL ANALYTICS
                    </div>
                    <div style="font-size:0.88rem;font-weight:700;letter-spacing:0.12em;color:#CBD5E1;margin-top:0.65rem;text-transform:uppercase;">
                        AI-POWERED MATCH PREDICTIONS &amp; LIVE FOOTBALL INTELLIGENCE
                    </div>
                </div>
                <div class="gold-pill">⚽ {html.escape(badge_text)}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_page_header(title: str, subtitle: str, badge_text: str) -> None:
    """Render a clean broadcast-style header for non-dashboard pages."""
    st.markdown(
        f"""
        <div class="page-header">
            <div>
                <h1 class="page-title">{html.escape(title)}</h1>
                <div class="page-subtitle">{html.escape(subtitle)}</div>
            </div>
            <div class="gold-pill">{html.escape(badge_text)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(label: str, value: str, delta: str = "", accent: str = "blue") -> str:
    """Return HTML markup for one broadcast KPI card."""
    cls = "kpi-card"
    if accent == "gold":
        cls += " gold-top"
    elif accent == "green":
        cls += " green-top"
    delta_html = f'<div class="kpi-delta">{html.escape(delta)}</div>' if delta else ""
    return (
        f'<div class="{cls}">'
        f'<div class="kpi-label">{html.escape(label)}</div>'
        f'<div class="kpi-value">{html.escape(value)}</div>'
        f"{delta_html}"
        "</div>"
    )


def render_form_pills(results: list[str]) -> str:
    """Return HTML badges for recent W/D/L sequence."""
    if not results:
        return '<span style="color:#94A3B8;font-size:0.8rem;">No recent matches</span>'
    pills = "".join(
        f'<span class="form-pill pill-{html.escape(r)}">{html.escape(r)}</span>'
        for r in results
    )
    return f'<div class="form-strip">{pills}</div>'


def render_probability_bars(home_team: str, away_team: str, probs: dict[str, float]) -> None:
    """Render horizontal probability bars with consistent broadcast colors."""
    rows = [
        (f"{home_team} (Home Win)", probs["Home Win"], "#22C55E"),
        ("Draw", probs["Draw"], "#F5C451"),
        (f"{away_team} (Away Win)", probs["Away Win"], "#38BDF8"),
    ]
    blocks = []
    for label, prob, color in rows:
        pct = max(0.0, min(100.0, prob * 100.0))
        blocks.append(
            f'<div class="prob-row">'
            f'<div class="prob-header"><span>{html.escape(label)}</span>'
            f'<span style="color:{color};">{pct:.1f}%</span></div>'
            f'<div class="prob-track"><div class="prob-fill" style="width:{pct:.1f}%;background:{color};"></div></div>'
            f"</div>"
        )
    st.markdown("".join(blocks), unsafe_allow_html=True)


def render_countdown_grid(fixtures: list[dict]) -> None:
    """Render upcoming fixture cards with a client-side 1-second IST countdown timer (zero API polling)."""
    if not fixtures:
        st.info("No upcoming scheduled fixtures available.")
        return

    cards_html = []
    for idx, f in enumerate(fixtures):
        h_crest = f.get("home_crest") or fallback_crest_data_uri(f["home_team"], f.get("home_tla"))
        a_crest = f.get("away_crest") or fallback_crest_data_uri(f["away_team"], f.get("away_tla"))
        stadium = f.get("stadium") or "Stadium TBA"
        cards_html.append(
            f"""
            <div class="fx-card">
                <div class="fx-top">
                    <span class="fx-md">MD {html.escape(str(f.get('matchday', '-')))}</span>
                    <span class="fx-dt">{html.escape(f['date_ist'])} • {html.escape(f['time_ist'])}</span>
                </div>
                <div class="fx-teams">
                    <div class="fx-team">
                        <img src="{html.escape(h_crest)}" alt="" />
                        <span>{html.escape(f['home_display'])}</span>
                    </div>
                    <div class="fx-vs">VS</div>
                    <div class="fx-team">
                        <img src="{html.escape(a_crest)}" alt="" />
                        <span>{html.escape(f['away_display'])}</span>
                    </div>
                </div>
                <div class="fx-venue">🏟️ {html.escape(stadium)}</div>
                <div class="fx-timer" data-epoch="{int(f['epoch_ms'])}" id="timer-{idx}">
                    -- : -- : -- : --
                </div>
                <div class="fx-units">
                    <span>DAYS</span><span>HOURS</span><span>MINS</span><span>SECS</span>
                </div>
            </div>
            """
        )

    rows_count = (len(fixtures) + 1) // 2
    height_px = max(210, rows_count * 188 + 20)

    html_doc = f"""
    <!DOCTYPE html>
    <html>
    <head>
    <style>
        body {{
            margin: 0;
            padding: 0;
            background: transparent;
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
            color: #F8FAFC;
        }}
        .grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(340px, 1fr));
            gap: 12px;
        }}
        .fx-card {{
            background: #17263D;
            border: 1px solid rgba(148, 163, 184, 0.18);
            border-top: 3px solid #F5C451;
            border-radius: 8px;
            padding: 12px 14px;
            box-sizing: border-box;
        }}
        .fx-top {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 10px;
            font-size: 12px;
        }}
        .fx-md {{
            background: rgba(245, 196, 81, 0.14);
            color: #F5C451;
            border: 1px solid rgba(245, 196, 81, 0.45);
            padding: 2px 7px;
            border-radius: 4px;
            font-weight: 800;
        }}
        .fx-dt {{
            color: #94A3B8;
            font-weight: 600;
        }}
        .fx-teams {{
            display: grid;
            grid-template-columns: 1fr auto 1fr;
            align-items: center;
            gap: 8px;
            margin-bottom: 8px;
        }}
        .fx-team {{
            display: flex;
            align-items: center;
            gap: 8px;
            font-weight: 800;
            font-size: 14px;
        }}
        .fx-team:last-child {{
            justify-content: flex-end;
            text-align: right;
            flex-direction: row-reverse;
        }}
        .fx-team img {{
            width: 28px;
            height: 28px;
            object-fit: contain;
        }}
        .fx-vs {{
            color: #F5C451;
            font-weight: 900;
            font-size: 12px;
            letter-spacing: 0.08em;
        }}
        .fx-venue {{
            font-size: 11px;
            color: #94A3B8;
            margin-bottom: 10px;
            text-align: center;
        }}
        .fx-timer {{
            background: #08111F;
            border: 1px solid rgba(56, 189, 248, 0.35);
            border-radius: 6px;
            padding: 7px 10px;
            text-align: center;
            font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
            font-size: 18px;
            font-weight: 800;
            letter-spacing: 0.08em;
            color: #38BDF8;
        }}
        .fx-timer.kickoff {{
            border-color: #F04452;
            color: #F04452;
            font-size: 13px;
            letter-spacing: 0.06em;
        }}
        .fx-units {{
            display: grid;
            grid-template-columns: repeat(4, 1fr);
            text-align: center;
            font-size: 9px;
            font-weight: 700;
            color: #94A3B8;
            margin-top: 4px;
            letter-spacing: 0.08em;
        }}
    </style>
    </head>
    <body>
        <div class="grid">{''.join(cards_html)}</div>
        <script>
            function pad(n) {{ return String(n).padStart(2, '0'); }}
            function updateTimers() {{
                const now = Date.now();
                document.querySelectorAll('.fx-timer').forEach(el => {{
                    const target = Number(el.getAttribute('data-epoch'));
                    const diff = target - now;
                    if (diff <= 0) {{
                        el.classList.add('kickoff');
                        el.textContent = 'KICKOFF WINDOW — REFRESH LIVE CENTRE';
                        return;
                    }}
                    const totalSec = Math.floor(diff / 1000);
                    const days = Math.floor(totalSec / 86400);
                    const hours = Math.floor((totalSec % 86400) / 3600);
                    const mins = Math.floor((totalSec % 3600) / 60);
                    const secs = totalSec % 60;
                    el.textContent = `${{pad(days)}} : ${{pad(hours)}} : ${{pad(mins)}} : ${{pad(secs)}}`;
                }});
            }}
            updateTimers();
            setInterval(updateTimers, 1000);
        </script>
    </body>
    </html>
    """
    components.html(html_doc, height=height_px, scrolling=False)


def render_live_scoreboard_grid(matches: list[dict], compact: bool = False) -> None:
    """Render live match cards with a client-side 1-second ticking MM:SS match clock."""
    if not matches:
        return

    cards_html = []
    for m in matches:
        h_crest = m.get("home_crest") or fallback_crest_data_uri(m["home_team"], m.get("home_tla"))
        a_crest = m.get("away_crest") or fallback_crest_data_uri(m["away_team"], m.get("away_tla"))
        sc_h = m["home_score"] if m["home_score"] is not None else 0
        sc_a = m["away_score"] if m["away_score"] is not None else 0
        ht_flag = "1" if m.get("ht_home") is not None else "0"
        ht_txt = f"HT {m['ht_home']}-{m['ht_away']}" if m.get("ht_home") is not None else ""
        api_min = "" if m.get("minute") is None else str(int(m["minute"]))
        stadium = m.get("stadium") or "La Liga"
        kickoff_ist = m.get("time_ist", "")
        h_name = m["home_display"] if compact else m["home_team"]
        a_name = m["away_display"] if compact else m["away_team"]

        cards_html.append(
            f"""
            <div class="live-card">
                <div class="live-top">
                    <span class="live-badge">
                        <span class="dot"></span>
                        LIVE • <span class="live-clock"
                            data-epoch="{int(m['epoch_ms'])}"
                            data-status="{html.escape(str(m['status']))}"
                            data-ht="{ht_flag}"
                            data-apimin="{html.escape(api_min)}">--:--</span>
                    </span>
                    <span class="live-meta">MD {html.escape(str(m.get('matchday', '-')))} • 🕒 {html.escape(kickoff_ist)} • 🏟️ {html.escape(stadium)}</span>
                </div>
                <div class="live-body">
                    <div class="live-team">
                        <img src="{html.escape(h_crest)}" alt="" />
                        <span>{html.escape(h_name)}</span>
                    </div>
                    <div class="live-score-box">
                        <div class="live-score">{sc_h} : {sc_a}</div>
                        <div class="live-ht">{html.escape(ht_txt)}</div>
                    </div>
                    <div class="live-team right">
                        <img src="{html.escape(a_crest)}" alt="" />
                        <span>{html.escape(a_name)}</span>
                    </div>
                </div>
            </div>
            """
        )

    height_px = max(138, len(matches) * 134 + 12)
    html_doc = f"""
    <!DOCTYPE html>
    <html>
    <head>
    <style>
        body {{
            margin: 0;
            padding: 0;
            background: transparent;
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
            color: #F8FAFC;
        }}
        .live-stack {{
            display: flex;
            flex-direction: column;
            gap: 10px;
        }}
        .live-card {{
            background: #17263D;
            border: 1px solid rgba(148, 163, 184, 0.22);
            border-left: 4px solid #F04452;
            border-radius: 8px;
            padding: 12px 16px;
            box-sizing: border-box;
        }}
        .live-top {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            flex-wrap: wrap;
            gap: 6px;
            margin-bottom: 10px;
        }}
        .live-badge {{
            display: inline-flex;
            align-items: center;
            gap: 6px;
            padding: 3px 9px;
            border-radius: 4px;
            background: rgba(240, 68, 82, 0.16);
            border: 1px solid #F04452;
            color: #F04452;
            font-size: 12px;
            font-weight: 800;
            letter-spacing: 0.06em;
            font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
        }}
        .dot {{
            width: 7px;
            height: 7px;
            border-radius: 50%;
            background: #F04452;
        }}
        .live-meta {{
            font-size: 12px;
            color: #94A3B8;
            font-weight: 600;
        }}
        .live-body {{
            display: grid;
            grid-template-columns: 1.4fr 0.85fr 1.4fr;
            align-items: center;
            gap: 10px;
        }}
        .live-team {{
            display: flex;
            align-items: center;
            gap: 10px;
            font-weight: 800;
            font-size: 16px;
        }}
        .live-team.right {{
            justify-content: flex-end;
            text-align: right;
            flex-direction: row-reverse;
        }}
        .live-team img {{
            width: 36px;
            height: 36px;
            object-fit: contain;
        }}
        .live-score-box {{
            text-align: center;
        }}
        .live-score {{
            font-size: 30px;
            font-weight: 900;
            letter-spacing: 0.06em;
            color: #F8FAFC;
            line-height: 1;
        }}
        .live-ht {{
            font-size: 11px;
            color: #F5C451;
            font-weight: 700;
            margin-top: 4px;
        }}
    </style>
    </head>
    <body>
        <div class="live-stack">{''.join(cards_html)}</div>
        <script>
            function pad(n) {{ return String(n).padStart(2, '0'); }}
            function updateLiveClocks() {{
                const now = Date.now();
                document.querySelectorAll('.live-clock').forEach(el => {{
                    const epoch = Number(el.getAttribute('data-epoch'));
                    const status = el.getAttribute('data-status');
                    const ht = el.getAttribute('data-ht') === '1';
                    const apiMin = el.getAttribute('data-apimin');

                    if (status === 'PAUSED' || status === 'HALFTIME') {{
                        el.textContent = 'HT • HALF-TIME';
                        return;
                    }}
                    if (apiMin !== '') {{
                        el.textContent = `${{apiMin}}'`;
                        return;
                    }}
                    const diffSec = Math.max(0, Math.floor((now - epoch) / 1000));
                    if (!ht) {{
                        if (diffSec <= 2700) {{
                            const mm = Math.floor(diffSec / 60);
                            const ss = diffSec % 60;
                            el.textContent = `~${{pad(mm)}}:${{pad(ss)}} (1H)`;
                        }} else {{
                            const extra = Math.floor((diffSec - 2700) / 60) + 1;
                            const ss = diffSec % 60;
                            el.textContent = `45+${{extra}}:${{pad(ss)}} (1H)`;
                        }}
                    }} else {{
                        const sec2h = Math.max(2700, diffSec - 900);
                        if (sec2h <= 5400) {{
                            const mm = Math.floor(sec2h / 60);
                            const ss = sec2h % 60;
                            el.textContent = `~${{pad(mm)}}:${{pad(ss)}} (2H)`;
                        }} else {{
                            const extra = Math.floor((sec2h - 5400) / 60) + 1;
                            const ss = sec2h % 60;
                            el.textContent = `90+${{extra}}:${{pad(ss)}} (2H)`;
                        }}
                    }}
                }});
            }}
            updateLiveClocks();
            setInterval(updateLiveClocks, 1000);
        </script>
    </body>
    </html>
    """
    components.html(html_doc, height=height_px, scrolling=False)
