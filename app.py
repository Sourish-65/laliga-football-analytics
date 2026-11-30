"""Main Streamlit entrypoint for La Liga Football Analytics Broadcast Platform."""

import html
import streamlit as st

from src.ui.analytics import load_team_assets
from src.ui.pages import (
    render_about,
    render_dashboard,
    render_live_match_centre,
    render_match_prediction,
    render_match_reports,
    render_model_performance,
    render_team_analysis,
    render_upcoming_fixtures,
)
from src.ui.theme import inject_custom_css

NAV_ITEMS = [
    ("🏠  Dashboard", "Dashboard"),
    ("⚽  Match Prediction", "Match Prediction"),
    ("🔴  Live Match Centre", "Live Match Centre"),
    ("⏱️  Upcoming Fixtures", "Upcoming Fixtures"),
    ("📑  Match Reports", "Match Reports"),
    ("📊  Team Analysis", "Team Analysis"),
    ("🎯  Model Performance", "Model Performance"),
    ("ℹ️  About Project", "About Project"),
]


def main() -> None:
    """Configure the broadcast dashboard, render sidebar navigation, and dispatch pages."""
    st.set_page_config(
        page_title="La Liga Football Analytics | Broadcast Platform",
        page_icon="⚽",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_custom_css()

    try:
        _, season_meta = load_team_assets()
        emblem = season_meta.get("emblem", "https://crests.football-data.org/laliga.png")
    except Exception:
        emblem = "https://crests.football-data.org/laliga.png"

    with st.sidebar:
        st.markdown(
            f"""
            <div class="brand-box">
                <img src="{html.escape(emblem)}" width="36" height="36" style="object-fit:contain;" />
                <div>
                    <div class="brand-title">LA LIGA ANALYTICS</div>
                    <div class="brand-sub">Broadcast Intelligence</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        labels = [item[0] for item in NAV_ITEMS]
        if "nav_selection" not in st.session_state:
            st.session_state["nav_selection"] = labels[0]
        if st.session_state.pop("_jump_to_prediction", False):
            st.session_state["nav_selection"] = labels[1]
        if st.session_state.pop("_jump_to_reports", False):
            st.session_state["nav_selection"] = labels[4]

        selected_label = st.radio("Navigation", labels, key="nav_selection", label_visibility="collapsed")
        active_page = dict(NAV_ITEMS)[selected_label]

        st.markdown(
            """
            <div style="margin-top:1.3rem;padding:0.75rem;background:#17263D;border:1px solid rgba(245,196,81,0.3);border-radius:8px;">
                <div style="font-size:0.7rem;text-transform:uppercase;letter-spacing:0.08em;color:#F5C451;font-weight:700;">ML Core (Read-Only)</div>
                <div style="font-size:0.84rem;color:#F8FAFC;font-weight:700;margin-top:0.2rem;">Purely Stats-Based Ensemble</div>
                <div style="font-size:0.74rem;color:#94A3B8;margin-top:0.15rem;">LR • HistGB • Poisson • RF</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    try:
        if active_page == "Dashboard":
            render_dashboard()
        elif active_page == "Match Prediction":
            render_match_prediction()
        elif active_page == "Live Match Centre":
            render_live_match_centre()
        elif active_page == "Upcoming Fixtures":
            render_upcoming_fixtures()
        elif active_page == "Match Reports":
            render_match_reports()
        elif active_page == "Team Analysis":
            render_team_analysis()
        elif active_page == "Model Performance":
            render_model_performance()
        elif active_page == "About Project":
            render_about()
    except FileNotFoundError as exc:
        st.error(str(exc))


if __name__ == "__main__":
    main()
