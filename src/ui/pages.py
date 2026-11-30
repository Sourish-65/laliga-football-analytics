"""Broadcast-grade page renderers for La Liga Football Analytics."""

import html
import altair as alt
import pandas as pd
import streamlit as st

from src.predict import get_available_teams, load_model, predict_match
from src.ui.analytics import (
    get_dashboard_overview,
    get_historical_match_stats,
    get_match_comparison,
    get_model_evaluation_details,
    get_season_matches,
    get_team_analysis,
    get_team_crest,
    get_upcoming_predictions,
    load_team_assets,
    predict_historical_match,
)
from src.ui.live_api import (
    API_CAPABILITIES,
    fetch_live_matches,
    fetch_match_detail,
    fetch_team_venues,
    format_live_clock,
    parse_api_matches,
    utc_to_ist_parts,
)
from src.ui.theme import (
    fallback_crest_data_uri,
    render_countdown_grid,
    render_form_pills,
    render_kpi_card,
    render_live_scoreboard_grid,
    render_page_header,
    render_probability_bars,
    render_stadium_hero,
)


def _style_chart(chart: alt.Chart) -> alt.Chart:
    """Apply consistent Deep Navy / Slate Blue styling to Altair visualizations."""
    return (
        chart.configure_view(strokeOpacity=0, fill="#17263D")
        .configure(background="#17263D")
        .configure_axis(
            labelColor="#94A3B8",
            titleColor="#F8FAFC",
            gridColor="rgba(148, 163, 184, 0.14)",
            domainColor="rgba(148, 163, 184, 0.22)",
            tickColor="rgba(148, 163, 184, 0.22)",
        )
        .configure_legend(labelColor="#F8FAFC", titleColor="#94A3B8")
        .configure_title(color="#F8FAFC", fontSize=14, anchor="start")
    )


def _get_live_schedule_bundle() -> tuple[dict, dict, dict]:
    """Fetch cached live API matches and stadium venue metadata with graceful fallback."""
    live_res = fetch_live_matches(season=2026)
    venues = fetch_team_venues(season=2026)
    parsed = parse_api_matches(live_res["payload"], team_venues=venues)
    return live_res, venues, parsed


def _render_api_status_banner(live_res: dict, key_suffix: str) -> None:
    """Render live API connection badge, IST refresh time, and manual refresh button."""
    col_info, col_btn = st.columns([4, 1])
    with col_info:
        if live_res["is_live_api"]:
            st.markdown(
                f'<span class="live-pill">● LIVE API SYNC</span> '
                f'<span style="color:#94A3B8;font-size:0.82rem;margin-left:0.5rem;">'
                f'football-data.org v4 • Updated {html.escape(live_res["fetched_at"])}</span>',
                unsafe_allow_html=True,
            )
        else:
            st.warning(f"{live_res.get('error', 'Using offline fallback cache.')} (Checked {live_res['fetched_at']})")
    with col_btn:
        if st.button("🔄 Refresh Feed", key=f"refresh_api_{key_suffix}", width="stretch"):
            fetch_live_matches.clear()
            fetch_match_detail.clear()
            st.rerun()


def _render_stat_comparison_bars(home_label: str, away_label: str, metrics: dict[str, tuple[float, float]]) -> None:
    """Render side-by-side horizontal broadcast comparison bars."""
    bars_html = []
    for metric_name, (h_val, a_val) in metrics.items():
        max_val = max(h_val, a_val, 0.01)
        h_pct = min(100.0, (h_val / max_val) * 100.0)
        a_pct = min(100.0, (a_val / max_val) * 100.0)
        h_disp = f"{int(h_val)}" if float(h_val).is_integer() else f"{h_val:.2f}"
        a_disp = f"{int(a_val)}" if float(a_val).is_integer() else f"{a_val:.2f}"
        bars_html.append(
            f'<div class="cmp-row">'
            f'<div class="cmp-labels">'
            f'<span style="color:#22C55E;">{h_disp}</span>'
            f'<span style="color:#94A3B8;">{html.escape(metric_name)}</span>'
            f'<span style="color:#38BDF8;">{a_disp}</span>'
            f'</div>'
            f'<div class="cmp-bars">'
            f'<div class="cmp-left-track"><div style="width:{h_pct:.1f}%;height:100%;background:#22C55E;"></div></div>'
            f'<div class="cmp-right-track"><div style="width:{a_pct:.1f}%;height:100%;background:#38BDF8;"></div></div>'
            f'</div></div>'
        )
    st.markdown("".join(bars_html), unsafe_allow_html=True)


def _render_match_comparison(home_team: str, away_team: str, context: dict | None = None) -> None:
    """Render Head-to-Head record, recent form, and attacking/defensive comparison."""
    cmp_data = get_match_comparison(home_team, away_team)
    st.markdown('<div class="section-heading">⚖️ Head-to-Head &amp; Tactical Comparison</div>', unsafe_allow_html=True)

    col_left, col_h2h, col_right = st.columns([1.2, 1.4, 1.2])
    with col_left:
        elo_txt = f"Elo {context['HomeElo']}" if context else "Home Side"
        st.markdown(
            f"""
            <div class="panel-card" style="text-align:center;">
                <div class="team-role">{html.escape(home_team)} • Recent 5</div>
                {render_form_pills(cmp_data['home_form'])}
                <div class="team-meta" style="margin-top:0.55rem;">{html.escape(elo_txt)}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col_h2h:
        st.markdown(
            f"""
            <div class="panel-card" style="text-align:center;">
                <div class="team-role">Head-to-Head ({cmp_data['h2h_total']} Meetings)</div>
                <div style="display:flex;justify-content:space-around;align-items:center;margin-top:0.35rem;">
                    <div>
                        <div style="font-size:1.45rem;font-weight:800;color:#22C55E;">{cmp_data['h2h_home_wins']}</div>
                        <div style="font-size:0.74rem;color:#94A3B8;">{html.escape(home_team)}</div>
                    </div>
                    <div>
                        <div style="font-size:1.45rem;font-weight:800;color:#F5C451;">{cmp_data['h2h_draws']}</div>
                        <div style="font-size:0.74rem;color:#94A3B8;">Draws</div>
                    </div>
                    <div>
                        <div style="font-size:1.45rem;font-weight:800;color:#38BDF8;">{cmp_data['h2h_away_wins']}</div>
                        <div style="font-size:0.74rem;color:#94A3B8;">{html.escape(away_team)}</div>
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col_right:
        elo_txt = f"Elo {context['AwayElo']}" if context else "Away Side"
        st.markdown(
            f"""
            <div class="panel-card" style="text-align:center;">
                <div class="team-role">{html.escape(away_team)} • Recent 5</div>
                {render_form_pills(cmp_data['away_form'])}
                <div class="team-meta" style="margin-top:0.55rem;">{html.escape(elo_txt)}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown('<div class="panel-card"><div class="section-heading">📊 Attacking, Defensive &amp; Venue Splits</div>', unsafe_allow_html=True)
    _render_stat_comparison_bars(home_team, away_team, cmp_data["metrics"])
    st.markdown("</div>", unsafe_allow_html=True)

    if not cmp_data["h2h_recent"].empty:
        with st.expander("Recent Head-to-Head Meetings"):
            st.dataframe(cmp_data["h2h_recent"], hide_index=True, width="stretch")


def _render_match_predictor_widget(
    key_prefix: str,
    upcoming_api_fixtures: list[dict],
    allow_historical_seasons: bool = True,
    show_comparison: bool = True,
) -> None:
    """Reusable broadcast Match Prediction panel backed by the read-only ML ensemble."""
    assets, season_meta = load_team_assets()
    overview = get_dashboard_overview()
    all_teams = get_available_teams()
    bundle = load_model()

    if allow_historical_seasons:
        season_options = [f"{season_meta['season_label']} (Upcoming / Current)"] + [
            s for s in overview["seasons"] if s != "26_27"
        ]
        selected_season = st.selectbox("Season", season_options, index=0, key=f"{key_prefix}_season")
        is_current_season = selected_season.startswith(season_meta["season_label"])
    else:
        selected_season = f"{season_meta['season_label']} (Upcoming / Current)"
        is_current_season = True

    match_date = None
    match_time_ist = None
    match_venue = None
    if is_current_season:
        use_fixture = False
        if upcoming_api_fixtures:
            mode = st.radio(
                "Match Selection",
                ["Upcoming La Liga Fixture", "Custom Matchup"],
                horizontal=True,
                key=f"{key_prefix}_mode",
            )
            use_fixture = mode == "Upcoming La Liga Fixture"

        if use_fixture and upcoming_api_fixtures:
            labels = [
                f"MD {f['matchday']} | {f['date_ist']} ({f['time_ist']}) — {f['home_team']} vs {f['away_team']}"
                for f in upcoming_api_fixtures
            ]
            f_idx = st.selectbox(
                "Select Match",
                range(len(labels)),
                format_func=labels.__getitem__,
                key=f"{key_prefix}_fix",
            )
            chosen = upcoming_api_fixtures[f_idx]
            home_team = chosen["home_team"]
            away_team = chosen["away_team"]
            match_date = chosen["date_iso"]
            match_time_ist = chosen.get("time_ist")
            match_venue = chosen.get("stadium")
        else:
            col_h, col_a = st.columns(2)
            idx_h = all_teams.index("Real Madrid") if "Real Madrid" in all_teams else 0
            idx_a = all_teams.index("Barcelona") if "Barcelona" in all_teams else 1
            home_team = col_h.selectbox("Home Team", all_teams, index=idx_h, key=f"{key_prefix}_home")
            away_team = col_a.selectbox("Away Team", all_teams, index=idx_a, key=f"{key_prefix}_away")
    else:
        season_df = get_season_matches(selected_season)
        season_teams = sorted(set(season_df["HomeTeam"]).union(set(season_df["AwayTeam"])))
        col_h, col_a = st.columns(2)
        home_team = col_h.selectbox("Home Team", season_teams, index=0, key=f"{key_prefix}_h_hist")
        away_team = col_a.selectbox("Away Team", season_teams, index=min(1, len(season_teams) - 1), key=f"{key_prefix}_a_hist")

    if home_team == away_team:
        st.warning("Home Team and Away Team must be different.")
        return

    h_crest = get_team_crest(home_team, assets)
    a_crest = get_team_crest(away_team, assets)
    h_tla = assets.get(home_team, {}).get("tla", home_team[:3].upper())
    a_tla = assets.get(away_team, {}).get("tla", away_team[:3].upper())

    sc_h, sc_vs, sc_a = st.columns([2, 0.9, 2])
    with sc_h:
        st.markdown(
            f"""
            <div class="team-showcase">
                <div class="team-role">Home Side</div>
                <img src="{html.escape(h_crest)}" width="62" height="62" style="object-fit:contain;" />
                <div class="team-name">{html.escape(home_team)}</div>
                <div class="team-meta">{html.escape(h_tla)}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with sc_vs:
        sub_txt = f"{match_date} • {match_time_ist}" if (match_date and match_time_ist) else (match_date or selected_season)
        venue_txt = f"🏟️ {match_venue}" if match_venue else ""
        st.markdown(
            f"""
            <div style="display:flex;flex-direction:column;align-items:center;justify-content:center;height:100%;padding:1.45rem 0;text-align:center;">
                <div style="font-size:1.4rem;font-weight:900;color:#F5C451;letter-spacing:0.08em;">VS</div>
                <div style="font-size:0.78rem;color:#94A3B8;margin-top:0.3rem;">{html.escape(sub_txt)}</div>
                <div style="font-size:0.72rem;color:#38BDF8;margin-top:0.2rem;">{html.escape(venue_txt)}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with sc_a:
        st.markdown(
            f"""
            <div class="team-showcase">
                <div class="team-role">Away Side</div>
                <img src="{html.escape(a_crest)}" width="62" height="62" style="object-fit:contain;" />
                <div class="team-name">{html.escape(away_team)}</div>
                <div class="team-meta">{html.escape(a_tla)}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height:0.75rem;'></div>", unsafe_allow_html=True)
    predict_clicked = st.button("⚽ PREDICT MATCH", type="primary", width="stretch", key=f"{key_prefix}_btn")
    selection_key = (selected_season, home_team, away_team, match_date)
    state_key = f"{key_prefix}_last_pred"

    if predict_clicked:
        with st.spinner("Running statistical ensemble probabilities..."):
            if is_current_season:
                computed = predict_match(home_team, away_team, match_date=match_date, bundle=bundle)
            else:
                computed = predict_historical_match(home_team, away_team, selected_season)
        st.session_state[state_key] = {"key": selection_key, "result": computed}

    saved = st.session_state.get(state_key)
    pred_context = None
    if saved and saved["key"] == selection_key:
        result = saved["result"]
        if result is None:
            st.warning(f"No recorded match between {home_team} and {away_team} in {selected_season}.")
        else:
            pred_context = result["context"]
            probs = result["probabilities"]
            top_outcome = max(probs, key=probs.get)
            xg = result.get("expected_goals", {})

            st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)
            o1, o2, o3 = st.columns(3)
            outcome_specs = [
                (o1, "HOME WIN", "Home Win", "#22C55E"),
                (o2, "DRAW", "Draw", "#F5C451"),
                (o3, "AWAY WIN", "Away Win", "#38BDF8"),
            ]
            for col, title_lbl, key, color in outcome_specs:
                is_win = key == top_outcome
                cls = "outcome-card winner" if is_win else "outcome-card"
                tag = '<div class="outcome-tag">Highest Probability</div>' if is_win else '<div style="height:20px;"></div>'
                col.markdown(
                    f"""
                    <div class="{cls}">
                        <div class="outcome-title">{title_lbl}</div>
                        <div class="outcome-pct" style="color:{color};">{probs[key]:.1%}</div>
                        {tag}
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            st.markdown("<div style='height:0.75rem;'></div>", unsafe_allow_html=True)
            st.markdown('<div class="panel-card"><div class="section-heading">🎯 Broadcast Probability Breakdown</div>', unsafe_allow_html=True)
            render_probability_bars(home_team, away_team, probs)
            if xg.get("home") is not None and xg.get("away") is not None:
                st.caption(f"Poisson Expected Goals (xG): **{home_team} {xg['home']:.2f} — {xg['away']:.2f} {away_team}**")
            if "actual" in result:
                act = result["actual"]
                st.info(f"Recorded Full-Time ({act['date']}): **{home_team} {act['score']} {away_team}** → **{act['result']}**")
            st.markdown("</div>", unsafe_allow_html=True)

            if result.get("model_breakdown"):
                with st.expander("Model-by-Model Ensemble Breakdown"):
                    bd_df = pd.DataFrame.from_dict(result["model_breakdown"], orient="index")
                    st.dataframe(bd_df.style.format("{:.1%}"), width="stretch")

    if show_comparison:
        st.markdown("<hr style='border-color:rgba(148,163,184,0.14);margin:1.35rem 0;'>", unsafe_allow_html=True)
        _render_match_comparison(home_team, away_team, context=pred_context)


# ---------------------------------------------------------------------------
# 1. DASHBOARD HOME PAGE (STADIUM HERO + FEATURED PREDICTION + OVERVIEW)
# ---------------------------------------------------------------------------
def render_dashboard() -> None:
    """Render the broadcast Dashboard with panoramic stadium hero and featured predictor."""
    overview = get_dashboard_overview()
    sm = overview["season_meta"]
    live_res, _, parsed = _get_live_schedule_bundle()

    badge = f"Season {sm['season_label']}"
    if sm.get("current_matchday"):
        badge += f" • MD {sm['current_matchday']} ({len(parsed['finished'])}/{sm['total']} Played)"

    render_stadium_hero(badge, sm["emblem"])

    # 4 Statistics KPI Cards
    c1, c2, c3, c4 = st.columns(4)
    c1.markdown(render_kpi_card("Total Matches Analysed", f"{overview['total_matches']:,}", "Seasons 2016–17 to 2026–27", accent="gold"), unsafe_allow_html=True)
    c2.markdown(render_kpi_card("Total Teams", str(overview["total_teams"]), "20 Active + 12 Historical Clubs", accent="blue"), unsafe_allow_html=True)
    c3.markdown(
        render_kpi_card("Model Accuracy", f"{overview['val_accuracy']:.1%}", f"4-Yr Mean: {overview['mean_4yr_accuracy']:.1%}", accent="green"),
        unsafe_allow_html=True,
    )
    c4.markdown(render_kpi_card("Available Features", str(overview["feature_count"]), "Elo, EWMA, Venue, Shots & Diffs", accent="blue"), unsafe_allow_html=True)

    st.markdown("<div style='height:1.1rem;'></div>", unsafe_allow_html=True)

    # Prominent Match Prediction Section near top-middle of Dashboard
    st.markdown(
        '<div class="panel-card featured"><div class="section-heading">⭐ Featured Match Prediction Engine</div>',
        unsafe_allow_html=True,
    )
    _render_match_predictor_widget(
        key_prefix="dash",
        upcoming_api_fixtures=parsed["upcoming"],
        allow_historical_seasons=False,
        show_comparison=False,
    )
    st.markdown("</div>", unsafe_allow_html=True)

    # Live / Upcoming Broadcast Strip
    col_live, col_elo = st.columns([1.15, 1.0])
    with col_live:
        st.markdown('<div class="section-heading">🔴 Live &amp; Next Matchday Pulse</div>', unsafe_allow_html=True)

        @st.fragment(run_every=15)
        def _dash_live_pulse() -> None:
            _, _, live_parsed = _get_live_schedule_bundle()
            if live_parsed["live"]:
                render_live_scoreboard_grid(live_parsed["live"][:4], compact=True)
            else:
                st.info("No La Liga matches are currently in play. Showing upcoming matchday AI predictions below.")

        _dash_live_pulse()

        upcoming_tups = tuple(
            (f.get("matchday"), f["date_iso"], f["time_ist"], f["home_team"], f["away_team"])
            for f in parsed["upcoming"][:6]
        )
        up_df = get_upcoming_predictions(limit=6, fixtures_override=upcoming_tups if upcoming_tups else None)
        if not up_df.empty:
            st.dataframe(up_df, hide_index=True, width="stretch")

    with col_elo:
        st.markdown('<div class="section-heading">🏆 Current Elo Power Rankings (Top 10)</div>', unsafe_allow_html=True)
        top_elo = overview["elo_ranking"].head(10).copy()
        elo_chart = (
            alt.Chart(top_elo)
            .mark_bar(cornerRadiusEnd=4, color="#22C55E")
            .encode(
                x=alt.X("Elo:Q", title="Pre-Match Elo Rating", scale=alt.Scale(zero=False)),
                y=alt.Y("Team:N", sort="-x", title=None),
                tooltip=["Team", "Elo"],
            )
            .properties(height=320)
        )
        st.altair_chart(_style_chart(elo_chart), width="stretch")


# ---------------------------------------------------------------------------
# 2. DEDICATED MATCH PREDICTION PAGE
# ---------------------------------------------------------------------------
def render_match_prediction() -> None:
    """Render the dedicated Match Prediction & Head-to-Head Comparison page."""
    _, season_meta = load_team_assets()
    _, _, parsed = _get_live_schedule_bundle()
    render_page_header(
        "Match Prediction",
        "Generate purely stats-based 1X2 probabilities, expected goals, and full head-to-head comparison.",
        f"Season {season_meta['season_label']}",
    )
    _render_match_predictor_widget(
        key_prefix="pred_page",
        upcoming_api_fixtures=parsed["upcoming"],
        allow_historical_seasons=True,
        show_comparison=True,
    )


# ---------------------------------------------------------------------------
# 3. LIVE MATCH CENTRE
# ---------------------------------------------------------------------------
def _render_broadcast_match_card(m: dict, is_live: bool = False) -> None:
    """Render a broadcasting-style scoreboard card for an ongoing or finished match."""
    h_crest = m.get("home_crest") or fallback_crest_data_uri(m["home_team"], m.get("home_tla"))
    a_crest = m.get("away_crest") or fallback_crest_data_uri(m["away_team"], m.get("away_tla"))
    sc_h = m["home_score"] if m["home_score"] is not None else "-"
    sc_a = m["away_score"] if m["away_score"] is not None else "-"
    ht_txt = f"HT {m['ht_home']}-{m['ht_away']}" if m.get("ht_home") is not None else ""
    stadium = m.get("stadium") or "Stadium TBA"
    clock_str = m.get("live_clock") or (f"{m['minute']}'" if m.get("minute") is not None else m["status"])
    kickoff_str = f"{m['date_ist']} • {m['time_ist']}" if m.get("time_ist") else m["date_ist"]

    pill_html = (
        f'<span class="live-pill">● LIVE • {html.escape(str(clock_str))}</span>'
        if is_live
        else f'<span class="blue-pill">FINAL • {html.escape(kickoff_str)}</span>'
    )
    card_cls = "broadcast-card live" if is_live else "broadcast-card"

    st.markdown(
        f"""
        <div class="{card_cls}">
            <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:0.5rem;margin-bottom:0.85rem;">
                <div>{pill_html}</div>
                <div style="font-size:0.78rem;color:#94A3B8;">MD {html.escape(str(m.get('matchday', '-')))} • 🕒 {html.escape(kickoff_str)} • 🏟️ {html.escape(stadium)}</div>
            </div>
            <div style="display:grid;grid-template-columns:1.4fr 0.9fr 1.4fr;align-items:center;gap:0.75rem;">
                <div style="display:flex;align-items:center;gap:0.7rem;">
                    <img src="{html.escape(h_crest)}" width="42" height="42" style="object-fit:contain;" />
                    <div>
                        <div style="font-weight:800;font-size:1.05rem;">{html.escape(m['home_team'])}</div>
                        <div style="font-size:0.72rem;color:#94A3B8;">HOME</div>
                    </div>
                </div>
                <div style="text-align:center;">
                    <div class="score-big">{sc_h} : {sc_a}</div>
                    <div style="font-size:0.74rem;color:#F5C451;margin-top:0.3rem;font-weight:700;">{html.escape(ht_txt)}</div>
                </div>
                <div style="display:flex;align-items:center;justify-content:flex-end;gap:0.7rem;text-align:right;">
                    <div>
                        <div style="font-weight:800;font-size:1.05rem;">{html.escape(m['away_team'])}</div>
                        <div style="font-size:0.72rem;color:#94A3B8;">AWAY</div>
                    </div>
                    <img src="{html.escape(a_crest)}" width="42" height="42" style="object-fit:contain;" />
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_live_match_centre() -> None:
    """Render Live Match Centre with 1-second live clock and 15-second score auto-sync."""
    _, season_meta = load_team_assets()
    render_page_header(
        "Live Match Centre",
        "Real-time La Liga scoreboards (1s live match clock • 15s live score sync in Asia/Kolkata IST).",
        f"Season {season_meta['season_label']}",
    )

    @st.fragment(run_every=15)
    def _live_centre_feed() -> None:
        live_res, _, parsed = _get_live_schedule_bundle()
        _render_api_status_banner(live_res, "live_centre")
        st.markdown("<div style='height:0.6rem;'></div>", unsafe_allow_html=True)

        if parsed["live"]:
            st.markdown('<div class="section-heading">🔴 Ongoing Matches</div>', unsafe_allow_html=True)
            render_live_scoreboard_grid(parsed["live"], compact=False)
            for m in parsed["live"]:
                if st.button(
                    f"📑 Open Live Match Report — {m['home_display']} vs {m['away_display']}",
                    key=f"open_live_rep_{m['id']}",
                ):
                    st.session_state["selected_report_match_id"] = m["id"]
                    st.session_state["_jump_to_reports"] = True
                    st.rerun()
        else:
            st.markdown(
                """
                <div class="panel-card" style="border-left:4px solid #38BDF8;">
                    <div class="section-heading">📡 No Ongoing La Liga Matches Right Now</div>
                    <p style="color:#94A3B8;font-size:0.9rem;margin:0;">
                        When a scheduled fixture reaches kickoff and <code>football-data.org</code> confirms status
                        <code>IN_PLAY</code> or <code>PAUSED</code>, it automatically appears here with a 1-second live clock.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )

        awaiting = [m for m in parsed["upcoming"] if m["is_past_kickoff"]]
        if awaiting:
            st.markdown('<div class="section-heading">⏳ Kickoff Window Reached (Awaiting API Confirmation)</div>', unsafe_allow_html=True)
            for m in awaiting[:4]:
                st.caption(
                    f"MD {m['matchday']} • {m['date_ist']} {m['time_ist']} — "
                    f"**{m['home_team']} vs {m['away_team']}** (Status: `{m['status']}`)"
                )

        st.markdown('<div class="section-heading">✅ Latest Completed Results (Matchday Feed)</div>', unsafe_allow_html=True)
        for m in parsed["finished"][:6]:
            _render_broadcast_match_card(m, is_live=False)
            if st.button(
                f"📑 View Match Report — {m['home_display']} vs {m['away_display']}",
                key=f"open_fin_rep_{m['id']}",
            ):
                st.session_state["selected_report_match_id"] = m["id"]
                st.session_state["_jump_to_reports"] = True
                st.rerun()

    _live_centre_feed()


# ---------------------------------------------------------------------------
# 4. UPCOMING FIXTURES & IST COUNTDOWN
# ---------------------------------------------------------------------------
def render_upcoming_fixtures() -> None:
    """Render Upcoming Fixtures with live 1-second IST countdowns and AI forecasts."""
    _, season_meta = load_team_assets()
    render_page_header(
        "Upcoming Fixtures",
        "Live Asia/Kolkata (IST) countdown timers — zero-polling 1-second client updates.",
        f"Season {season_meta['season_label']} • IST",
    )

    live_res, _, parsed = _get_live_schedule_bundle()
    _render_api_status_banner(live_res, "upcoming_fix")
    st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)

    upcoming = parsed["upcoming"]
    if not upcoming:
        st.info("All scheduled fixtures in the current dataset are completed or live.")
        return

    matchdays = sorted({m["matchday"] for m in upcoming if m.get("matchday") is not None})
    md_options = ["Next 8 Fixtures"] + [f"Matchday {md}" for md in matchdays[:5]]
    selected_md = st.selectbox("Filter Schedule", md_options, index=0)

    if selected_md == "Next 8 Fixtures":
        display_fixtures = upcoming[:8]
    else:
        target_md = int(selected_md.replace("Matchday ", ""))
        display_fixtures = [m for m in upcoming if m.get("matchday") == target_md]

    render_countdown_grid(display_fixtures)

    st.markdown("<div style='height:0.9rem;'></div>", unsafe_allow_html=True)
    st.markdown('<div class="section-heading">🤖 AI Predictions for Upcoming Fixtures</div>', unsafe_allow_html=True)
    upcoming_tups = tuple(
        (f.get("matchday"), f["date_iso"], f["time_ist"], f["home_team"], f["away_team"])
        for f in upcoming[:10]
    )
    up_preds = get_upcoming_predictions(limit=10, fixtures_override=upcoming_tups if upcoming_tups else None)
    if not up_preds.empty:
        st.dataframe(up_preds, hide_index=True, width="stretch")


# ---------------------------------------------------------------------------
# 5. MATCH REPORTS (LIVE API + HISTORICAL FULL STATS)
# ---------------------------------------------------------------------------
def _render_api_capability_notice() -> None:
    """Transparently explain what football-data.org free tier supports vs omits."""
    st.info(
        "**Data Provider Capability (`football-data.org` v4 current plan):** Live/final scores, half-time scores, "
        "fixture schedules, stadium venues, and referees are retrieved directly from the API. "
        "Play-by-play timeline events (goal scorers, cards, substitutions, VAR), live possession/shots, and live text "
        "commentary are **not included** in this API tier (those fields return empty from `/v4/matches/{id}`), "
        "so they are never fabricated. Full historical match statistics are available under **Historical Match Report (2016–2026)** below."
    )


def render_match_reports() -> None:
    """Render Live/Recent API Match Reports and full-stats Historical Match Reports."""
    _, season_meta = load_team_assets()
    render_page_header(
        "Match Reports",
        "Official match information, timelines, team comparison stats, and verified post-match summaries.",
        f"Real-Time & Archive • {season_meta['season_label']}",
    )

    report_mode = st.radio(
        "Report Source",
        ["2026–27 Live & Recent Matches (API)", "Historical Match Archive (2016–2026 Full Stats)"],
        horizontal=True,
    )

    if report_mode.startswith("2026–27"):
        live_res, venues, parsed = _get_live_schedule_bundle()
        _render_api_status_banner(live_res, "reports")
        candidates = parsed["live"] + parsed["finished"][:25]
        if not candidates:
            st.info("No ongoing or finished 2026–27 matches available yet.")
            return

        labels = [
            f"[{'LIVE' if m['status'] != 'FINISHED' else 'FT'}] MD {m['matchday']} | {m['date_ist']} ({m['time_ist']}) — "
            f"{m['home_team']} {m['home_score'] if m['home_score'] is not None else '-'}:"
            f"{m['away_score'] if m['away_score'] is not None else '-'} {m['away_team']}"
            for m in candidates
        ]

        preselect_id = st.session_state.get("selected_report_match_id")
        default_idx = 0
        if preselect_id is not None:
            for i, m in enumerate(candidates):
                if m["id"] == preselect_id:
                    default_idx = i
                    break

        idx = st.selectbox("Select Match", range(len(labels)), index=default_idx, format_func=labels.__getitem__)
        selected_summary = candidates[idx]
        detail_res = fetch_match_detail(selected_summary["id"])
        raw_detail = detail_res["data"] or {}
        if detail_res.get("error"):
            st.caption(f"Detail note: {detail_res['error']}")

        ist = utc_to_ist_parts(raw_detail.get("utcDate", selected_summary["utcDate"]))
        score_obj = raw_detail.get("score") or {}
        ft = score_obj.get("fullTime") or {}
        ht = score_obj.get("halfTime") or {}
        home_sc = ft.get("home", selected_summary["home_score"])
        away_sc = ft.get("away", selected_summary["away_score"])
        ht_h = ht.get("home", selected_summary["ht_home"])
        ht_a = ht.get("away", selected_summary["ht_away"])
        status = raw_detail.get("status", selected_summary["status"])
        minute = raw_detail.get("minute", selected_summary["minute"])
        stadium = raw_detail.get("venue") or (venues.get(selected_summary["home_team"]) or {}).get("venue") or "Not provided by API"
        refs = [r.get("name") for r in (raw_detail.get("referees") or []) if r.get("name")]
        referee = refs[0] if refs else (selected_summary.get("referee") or "Not assigned")
        is_finished = status == "FINISHED"

        # A. Match Information
        st.markdown("### A. Match Information")
        merged_card = {
            **selected_summary,
            "home_score": home_sc,
            "away_score": away_sc,
            "ht_home": ht_h,
            "ht_away": ht_a,
            "status": status,
            "minute": minute,
            "live_clock": format_live_clock(status, raw_detail.get("utcDate", selected_summary["utcDate"]), ht_h, minute),
            "date_ist": ist["date_ist"],
            "time_ist": ist["time_ist"],
            "epoch_ms": ist["epoch_ms"],
            "stadium": stadium,
        }
        if not is_finished:
            render_live_scoreboard_grid([merged_card], compact=False)
        else:
            _render_broadcast_match_card(merged_card, is_live=False)

        i1, i2, i3, i4 = st.columns(4)
        i1.markdown(render_kpi_card("Competition", selected_summary["competition"], f"Matchday {selected_summary['matchday']}", accent="gold"), unsafe_allow_html=True)
        i2.markdown(render_kpi_card("Stadium", stadium, "Home Venue", accent="blue"), unsafe_allow_html=True)
        i3.markdown(render_kpi_card("Kickoff (IST)", ist["date_ist"], ist["time_ist"], accent="blue"), unsafe_allow_html=True)
        i4.markdown(render_kpi_card("Status / Referee", status, f"Ref: {referee}", accent="green" if is_finished else "gold"), unsafe_allow_html=True)

        st.markdown("<div style='height:0.8rem;'></div>", unsafe_allow_html=True)

        # B. Match Timeline & D. Commentary (strictly real API events only)
        goals = raw_detail.get("goals") or []
        bookings = raw_detail.get("bookings") or []
        subs = raw_detail.get("substitutions") or []
        penalties = raw_detail.get("penalties") or []
        api_stats = raw_detail.get("statistics")

        col_tl, col_st = st.columns(2)
        with col_tl:
            st.markdown("### B. Match Timeline & Commentary")
            events = []
            for g in goals:
                scorer = (g.get("scorer") or {}).get("name", "Goal")
                assist = (g.get("assist") or {}).get("name")
                txt = f"⚽ Goal — {scorer}" + (f" (Assist: {assist})" if assist else "")
                events.append((g.get("minute") or 0, txt))
            for b in bookings:
                player = (b.get("player") or {}).get("name", "Player")
                card = b.get("card", "YELLOW_CARD")
                icon = "🟥" if "RED" in str(card) else "🟨"
                events.append((b.get("minute") or 0, f"{icon} {card.replace('_', ' ').title()} — {player}"))
            for s in subs:
                p_in = (s.get("playerIn") or {}).get("name", "In")
                p_out = (s.get("playerOut") or {}).get("name", "Out")
                events.append((s.get("minute") or 0, f"🔄 Substitution — {p_in} for {p_out}"))
            for p in penalties:
                player = (p.get("player") or {}).get("name", "Penalty")
                events.append((p.get("minute") or 0, f"🎯 Penalty — {player}"))

            if ht_h is not None and ht_a is not None:
                events.append((45, f"⏱️ Half-Time: {selected_summary['home_display']} {ht_h} - {ht_a} {selected_summary['away_display']}"))
            if is_finished and home_sc is not None and away_sc is not None:
                events.append((90, f"🏁 Full-Time: {selected_summary['home_display']} {home_sc} - {away_sc} {selected_summary['away_display']}"))

            events.sort(key=lambda x: x[0])
            if events:
                tl_df = pd.DataFrame([{"Minute": f"{m}'", "Event": txt} for m, txt in events])
                st.dataframe(tl_df, hide_index=True, width="stretch")
            if not (goals or bookings or subs or penalties):
                _render_api_capability_notice()

        with col_st:
            st.markdown("### C. Live Match Statistics")
            if api_stats:
                st.json(api_stats)
            else:
                st.warning(
                    "In-play match statistics (possession, shots, corners, fouls, offsides, pass accuracy) are not "
                    "returned by the current `football-data.org` free tier."
                )
                st.markdown('<div class="panel-card"><div class="section-heading">Pre-Match Team Form Snapshot</div>', unsafe_allow_html=True)
                cmp_data = get_match_comparison(selected_summary["home_team"], selected_summary["away_team"])
                _render_stat_comparison_bars(selected_summary["home_team"], selected_summary["away_team"], cmp_data["metrics"])
                st.markdown("</div>", unsafe_allow_html=True)

        # E. Match Report Summary (strict distinction between finished vs ongoing)
        st.markdown("### E. Match Report Summary")
        if is_finished:
            winner = score_obj.get("winner")
            verdict = (
                f"{selected_summary['home_team']} Win"
                if winner == "HOME_TEAM"
                else (f"{selected_summary['away_team']} Win" if winner == "AWAY_TEAM" else "Draw")
            )
            st.markdown(
                f"""
                <div class="panel-card" style="border-left:4px solid #22C55E;">
                    <div class="section-heading">🏁 Final Match Report</div>
                    <p style="margin:0.2rem 0;color:#F8FAFC;">
                        <strong>Final Score:</strong> {html.escape(selected_summary['home_team'])} <strong>{home_sc} - {away_sc}</strong> {html.escape(selected_summary['away_team'])}
                        (Half-Time: {ht_h} - {ht_a})
                    </p>
                    <p style="margin:0.2rem 0;color:#22C55E;"><strong>Result:</strong> {html.escape(verdict)}</p>
                    <p style="margin:0.2rem 0;color:#94A3B8;">Venue: {html.escape(stadium)} • Referee: {html.escape(referee)}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f"""
                <div class="panel-card" style="border-left:4px solid #F04452;">
                    <div class="section-heading">🔴 Ongoing Match Status (In Progress)</div>
                    <p style="margin:0.2rem 0;color:#F8FAFC;">
                        <strong>Current Score:</strong> {html.escape(selected_summary['home_team'])} <strong>{home_sc} - {away_sc}</strong> {html.escape(selected_summary['away_team'])}
                    </p>
                    <p style="margin:0.2rem 0;color:#F5C451;"><strong>Status:</strong> {html.escape(status)} {f"({minute}')" if minute else ""}</p>
                    <p style="margin:0.2rem 0;color:#94A3B8;">Final match report will be available once the match finishes.</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
    else:
        # Full-stats Historical Match Report (from matches_cleaned.csv)
        overview = get_dashboard_overview()
        hist_seasons = [s for s in overview["seasons"] if s != "26_27"]
        selected_season = st.selectbox("Select Historical Season", hist_seasons, index=0)
        season_df = get_season_matches(selected_season)
        match_labels = [
            f"{r['DateStr']} — {r['HomeTeam']} {int(r['FTHG'])}:{int(r['FTAG'])} {r['AwayTeam']}"
            for _, r in season_df.iloc[::-1].iterrows()
        ]
        rev_df = season_df.iloc[::-1].reset_index(drop=True)
        m_idx = st.selectbox("Select Completed Match", range(len(match_labels)), format_func=match_labels.__getitem__)
        chosen_row = rev_df.iloc[m_idx]
        rep = get_historical_match_stats(selected_season, chosen_row["HomeTeam"], chosen_row["AwayTeam"])
        if rep:
            assets, _ = load_team_assets()
            _render_broadcast_match_card(
                {
                    "id": 0,
                    "matchday": selected_season,
                    "status": "FINISHED",
                    "date_ist": rep["date"],
                    "home_team": rep["home_team"],
                    "away_team": rep["away_team"],
                    "home_display": rep["home_team"],
                    "away_display": rep["away_team"],
                    "home_crest": get_team_crest(rep["home_team"], assets),
                    "away_crest": get_team_crest(rep["away_team"], assets),
                    "home_score": rep["home_score"],
                    "away_score": rep["away_score"],
                    "ht_home": rep["ht_home"],
                    "ht_away": rep["ht_away"],
                    "stadium": "Historical La Liga Archive",
                },
                is_live=False,
            )
            st.markdown('<div class="panel-card"><div class="section-heading">📊 Official Recorded Match Statistics</div>', unsafe_allow_html=True)
            stats_dict = {lbl: (float(h), float(a)) for lbl, h, a in rep["stats"]}
            _render_stat_comparison_bars(rep["home_team"], rep["away_team"], stats_dict)
            st.markdown("</div>", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# 6. TEAM ANALYSIS
# ---------------------------------------------------------------------------
def render_team_analysis() -> None:
    """Render detailed team performance, home/away splits, W/D/L stats, and Elo trend."""
    assets, season_meta = load_team_assets()
    overview = get_dashboard_overview()
    teams = get_available_teams()

    render_page_header(
        "Team Analysis",
        "Club performance metrics, recent form, home/away splits, and Elo rating trajectory.",
        f"Season {season_meta['season_label']}",
    )

    col_t, col_s = st.columns([1.4, 1.0])
    default_idx = teams.index("Real Madrid") if "Real Madrid" in teams else 0
    selected_team = col_t.selectbox("Select Club", teams, index=default_idx)
    season_choices = ["All Seasons"] + overview["seasons"]
    selected_season = col_s.selectbox("Season Scope", season_choices, index=0)

    analysis = get_team_analysis(selected_team, selected_season)
    if analysis["empty"]:
        st.info(f"No matches recorded for {selected_team} in {selected_season}.")
        return

    ov = analysis["overall"]
    hm = analysis["home"]
    aw = analysis["away"]
    crest = get_team_crest(selected_team, assets)

    st.markdown(
        f"""
        <div class="panel-card" style="display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:1rem;">
            <div style="display:flex;align-items:center;gap:1rem;">
                <img src="{html.escape(crest)}" width="54" height="54" style="object-fit:contain;" />
                <div>
                    <div style="font-size:1.3rem;font-weight:800;">{html.escape(selected_team)}</div>
                    <div style="font-size:0.84rem;color:#94A3B8;">Scope: {html.escape(selected_season)} • {ov['matches']} Matches</div>
                </div>
            </div>
            <div style="text-align:right;">
                <div style="font-size:0.72rem;color:#94A3B8;text-transform:uppercase;font-weight:700;">Recent 5 Form</div>
                {render_form_pills(analysis['recent_form'])}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    k1, k2, k3, k4 = st.columns(4)
    k1.markdown(render_kpi_card("Win Rate", f"{ov['win_pct']}%", f"{ov['wins']}W - {ov['draws']}D - {ov['losses']}L", accent="green"), unsafe_allow_html=True)
    k2.markdown(render_kpi_card("Points / Match", f"{ov['ppg']:.2f}", f"Total Points: {ov['pts']}", accent="gold"), unsafe_allow_html=True)
    k3.markdown(render_kpi_card("Goals Scored / Match", f"{ov['gf_pg']:.2f}", f"Total GF: {ov['gf']}", accent="blue"), unsafe_allow_html=True)
    k4.markdown(render_kpi_card("Goal Difference", f"{ov['gd']:+d}", f"Conceded: {ov['ga']} ({ov['ga_pg']:.2f}/m)", accent="blue"), unsafe_allow_html=True)

    st.markdown("<div style='height:0.85rem;'></div>", unsafe_allow_html=True)
    c_left, c_right = st.columns(2)
    with c_left:
        st.markdown('<div class="section-heading">🏟️ Home vs. Away Performance</div>', unsafe_allow_html=True)
        venue_df = pd.DataFrame(
            [
                {"Venue": "Home", "Metric": "Win %", "Value": hm["win_pct"]},
                {"Venue": "Away", "Metric": "Win %", "Value": aw["win_pct"]},
                {"Venue": "Home", "Metric": "Points/Match ×25", "Value": round(hm["ppg"] * 25, 1)},
                {"Venue": "Away", "Metric": "Points/Match ×25", "Value": round(aw["ppg"] * 25, 1)},
                {"Venue": "Home", "Metric": "Goals/Match ×25", "Value": round(hm["gf_pg"] * 25, 1)},
                {"Venue": "Away", "Metric": "Goals/Match ×25", "Value": round(aw["gf_pg"] * 25, 1)},
            ]
        )
        venue_chart = (
            alt.Chart(venue_df)
            .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
            .encode(
                x=alt.X("Metric:N", title=None),
                y=alt.Y("Value:Q", title="Scaled Score (0–100)"),
                xOffset="Venue:N",
                color=alt.Color("Venue:N", scale=alt.Scale(domain=["Home", "Away"], range=["#22C55E", "#38BDF8"])),
                tooltip=["Venue", "Metric", "Value"],
            )
            .properties(height=280)
        )
        st.altair_chart(_style_chart(venue_chart), width="stretch")

    with c_right:
        st.markdown('<div class="section-heading">📊 Win / Draw / Loss Breakdown</div>', unsafe_allow_html=True)
        wdl_df = pd.DataFrame(
            [
                {"Venue": "Home", "Result": "Win", "Matches": hm["wins"]},
                {"Venue": "Home", "Result": "Draw", "Matches": hm["draws"]},
                {"Venue": "Home", "Result": "Loss", "Matches": hm["losses"]},
                {"Venue": "Away", "Result": "Win", "Matches": aw["wins"]},
                {"Venue": "Away", "Result": "Draw", "Matches": aw["draws"]},
                {"Venue": "Away", "Result": "Loss", "Matches": aw["losses"]},
            ]
        )
        wdl_chart = (
            alt.Chart(wdl_df)
            .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
            .encode(
                x=alt.X("Result:N", sort=["Win", "Draw", "Loss"], title=None),
                y=alt.Y("Matches:Q", title="Matches"),
                xOffset="Venue:N",
                color=alt.Color("Result:N", scale=alt.Scale(domain=["Win", "Draw", "Loss"], range=["#22C55E", "#F5C451", "#F04452"])),
                tooltip=["Venue", "Result", "Matches"],
            )
            .properties(height=280)
        )
        st.altair_chart(_style_chart(wdl_chart), width="stretch")

    split_df = pd.DataFrame(
        [
            {"Split": "Overall", "Matches": ov["matches"], "W": ov["wins"], "D": ov["draws"], "L": ov["losses"], "GF": ov["gf"], "GA": ov["ga"], "PPG": ov["ppg"], "Win %": ov["win_pct"]},
            {"Split": "Home", "Matches": hm["matches"], "W": hm["wins"], "D": hm["draws"], "L": hm["losses"], "GF": hm["gf"], "GA": hm["ga"], "PPG": hm["ppg"], "Win %": hm["win_pct"]},
            {"Split": "Away", "Matches": aw["matches"], "W": aw["wins"], "D": aw["draws"], "L": aw["losses"], "GF": aw["gf"], "GA": aw["ga"], "PPG": aw["ppg"], "Win %": aw["win_pct"]},
        ]
    )
    st.dataframe(split_df, hide_index=True, width="stretch")

    if not analysis["elo_series"].empty:
        st.markdown('<div class="section-heading">📈 Pre-Match Elo Rating Progression</div>', unsafe_allow_html=True)
        elo_line = (
            alt.Chart(analysis["elo_series"])
            .mark_line(color="#38BDF8", strokeWidth=2.5)
            .encode(
                x=alt.X("Date:T", title="Match Date"),
                y=alt.Y("Elo:Q", title="Elo Rating", scale=alt.Scale(zero=False)),
                tooltip=[alt.Tooltip("Date:T", format="%Y-%m-%d"), alt.Tooltip("Elo:Q", format=".1f")],
            )
            .properties(height=250)
        )
        st.altair_chart(_style_chart(elo_line), width="stretch")

    st.markdown('<div class="section-heading">🗓️ Recent Matches</div>', unsafe_allow_html=True)
    st.dataframe(analysis["recent_matches"], hide_index=True, width="stretch")


# ---------------------------------------------------------------------------
# 7. MODEL PERFORMANCE
# ---------------------------------------------------------------------------
def render_model_performance() -> None:
    """Render real out-of-sample evaluation metrics, confusion matrix, and feature importance."""
    _, season_meta = load_team_assets()
    render_page_header(
        "Model Performance",
        "Verified walk-forward and untouched holdout metrics from the read-only ML ensemble.",
        f"Season {season_meta['season_label']}",
    )

    eval_data = get_model_evaluation_details()
    scope = st.radio(
        "Evaluation Dataset",
        ["Untouched Holdout: 2025–26 (380 Matches)", "Walk-Forward Validation: 2022–25 (1,140 Matches)"],
        horizontal=True,
    )
    stats = eval_data["holdout"] if scope.startswith("Untouched") else eval_data["walk_forward"]

    m1, m2, m3, m4 = st.columns(4)
    m1.markdown(render_kpi_card("Accuracy", f"{stats['accuracy']:.2%}", "Overall 1X2 correctness", accent="green"), unsafe_allow_html=True)
    m2.markdown(render_kpi_card("Macro F1-Score", f"{stats['macro_f1']:.4f}", "Unweighted mean class F1", accent="gold"), unsafe_allow_html=True)
    m3.markdown(render_kpi_card("Balanced Accuracy", f"{stats['balanced_accuracy']:.2%}", "Average per-class recall", accent="blue"), unsafe_allow_html=True)
    m4.markdown(render_kpi_card("Log Loss", f"{stats['log_loss']:.4f}", "Probability calibration", accent="blue"), unsafe_allow_html=True)

    st.markdown("<div style='height:0.85rem;'></div>", unsafe_allow_html=True)
    col_cm, col_cr = st.columns([1.0, 1.2])
    with col_cm:
        st.markdown('<div class="section-heading">🧮 Confusion Matrix</div>', unsafe_allow_html=True)
        cm = stats["confusion_matrix"]
        labels = stats["labels"]
        cm_df = pd.DataFrame(
            [{"Actual": a, "Predicted": p, "Count": int(cm[i, j])} for i, a in enumerate(labels) for j, p in enumerate(labels)]
        )
        heatmap = (
            alt.Chart(cm_df)
            .mark_rect(cornerRadius=3)
            .encode(
                x=alt.X("Predicted:N", sort=labels),
                y=alt.Y("Actual:N", sort=labels),
                color=alt.Color("Count:Q", scale=alt.Scale(scheme="blues"), legend=None),
                tooltip=["Actual", "Predicted", "Count"],
            )
        )
        text = heatmap.mark_text(fontSize=15, fontWeight="bold").encode(
            text="Count:Q",
            color=alt.condition(alt.datum.Count > cm.max() * 0.45, alt.value("#08111F"), alt.value("#F8FAFC")),
        )
        st.altair_chart(_style_chart((heatmap + text).properties(height=280)), width="stretch")

    with col_cr:
        st.markdown('<div class="section-heading">📋 Classification Report</div>', unsafe_allow_html=True)
        st.dataframe(
            stats["report_df"].style.format({"Precision": "{:.3f}", "Recall": "{:.3f}", "F1-Score": "{:.3f}"}),
            hide_index=True,
            width="stretch",
        )
        st.caption(
            "All metrics come directly from evaluating the trained ensemble on out-of-sample matches without modifying "
            "hyperparameters, features, or saved model weights."
        )

    st.markdown("<div style='height:0.6rem;'></div>", unsafe_allow_html=True)
    col_mc, col_fi = st.columns(2)
    with col_mc:
        st.markdown('<div class="section-heading">⚖️ Ensemble Component Comparison</div>', unsafe_allow_html=True)
        comp_df = eval_data["model_comparison"]
        if not comp_df.empty:
            comp_chart = (
                alt.Chart(comp_df)
                .mark_bar(cornerRadiusEnd=4, color="#38BDF8")
                .encode(
                    x=alt.X("Mean_4Yr_Accuracy:Q", title="4-Season Mean Accuracy", scale=alt.Scale(domain=[0.50, 0.56])),
                    y=alt.Y("Model:N", sort="-x", title=None),
                    tooltip=["Model", "Val_Accuracy", "Holdout_Accuracy", "Mean_4Yr_Accuracy", "Mean_4Yr_LogLoss"],
                )
                .properties(height=290)
            )
            st.altair_chart(_style_chart(comp_chart), width="stretch")
            st.dataframe(comp_df, hide_index=True, width="stretch")

    with col_fi:
        st.markdown('<div class="section-heading">🌟 Top 15 Feature Importance</div>', unsafe_allow_html=True)
        fi_df = eval_data["feature_importance"].head(15)
        if not fi_df.empty:
            fi_chart = (
                alt.Chart(fi_df)
                .mark_bar(cornerRadiusEnd=4, color="#22C55E")
                .encode(
                    x=alt.X("Importance:Q", title="Relative Importance"),
                    y=alt.Y("Feature:N", sort="-x", title=None),
                    tooltip=["Feature", alt.Tooltip("Importance:Q", format=".4f")],
                )
                .properties(height=410)
            )
            st.altair_chart(_style_chart(fi_chart), width="stretch")


# ---------------------------------------------------------------------------
# 8. ABOUT PROJECT
# ---------------------------------------------------------------------------
def render_about() -> None:
    """Render About Project documentation and Football API capability disclosure."""
    overview = get_dashboard_overview()
    sm = overview["season_meta"]
    render_page_header(
        "About Project",
        "Broadcast platform architecture, read-only ML prediction engine, and API capabilities.",
        f"Season {sm['season_label']}",
    )

    c1, c2 = st.columns(2)
    with c1:
        st.markdown(
            """
            <div class="panel-card">
                <div class="section-heading">🧠 Read-Only ML Prediction Engine</div>
                <p style="color:#94A3B8;font-size:0.9rem;line-height:1.6;">
                    All probabilities are generated directly by the trained purely stats-based ensemble without betting odds:
                </p>
                <ul style="color:#F8FAFC;font-size:0.88rem;line-height:1.65;">
                    <li><strong>Logistic Regression (30%)</strong> on 9 core Elo, EWMA, and strength differentials.</li>
                    <li><strong>HistGradientBoosting (25%)</strong> across all 69 model features.</li>
                    <li><strong>Dixon-Coles Poisson GLM (25%)</strong> predicting expected goals (λ<sub>H</sub>, λ<sub>A</sub>).</li>
                    <li><strong>Random Forest (20%)</strong> on 26 low-collinearity team features.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            """
            <div class="panel-card">
                <div class="section-heading">📡 Real-Time Football API Integration</div>
                <p style="color:#94A3B8;font-size:0.9rem;line-height:1.6;">
                    Live fixtures, scores, and stadium metadata use <code>football-data.org</code> v4 with TTL caching and
                    <code>Asia/Kolkata</code> (IST) conversion:
                </p>
                <ul style="color:#F8FAFC;font-size:0.88rem;line-height:1.65;">
                    <li><strong>Supported:</strong> Live scores, fixture schedules, match statuses, half-time scores, club crests, stadiums, and referees.</li>
                    <li><strong>Plan Limitations:</strong> Play-by-play events (goals, cards, subs, VAR), live possession/shots, and live text commentary are omitted by the current free tier and never fabricated.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    cap_rows = [
        {"Capability": k.replace("_", " ").title(), "Supported by Current API": "Yes" if v else "No (Not on Free Tier)"}
        for k, v in API_CAPABILITIES.items()
    ]
    st.dataframe(pd.DataFrame(cap_rows), hide_index=True, width="stretch")
