"""Real-time football-data.org v4 API client with caching, IST timezone, and graceful fallback."""

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import requests
import streamlit as st
from dotenv import load_dotenv

from src.data_preprocessing import normalize_team_name

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
RAW_FALLBACK_JSON = PROJECT_ROOT / "data" / "raw" / "laliga_2026_27.json"
IST_TZ = ZoneInfo("Asia/Kolkata")
BASE_API = "https://api.football-data.org/v4"

LIVE_STATUSES = {"IN_PLAY", "PAUSED", "HALFTIME", "LIVE"}
UPCOMING_STATUSES = {"SCHEDULED", "TIMED"}

# Verified capability matrix for the integrated football-data.org v4 plan
API_CAPABILITIES = {
    "live_scores": True,
    "fixtures": True,
    "team_info": True,
    "stadium_info": True,  # via /v4/competitions/PD/teams
    "half_time_and_referees": True,
    "match_events_timeline": False,  # goals/cards/subs/VAR return None on current plan
    "live_match_statistics": False,  # possession/shots/corners/passes return None on current plan
    "live_commentary": False,
}


def _get_headers() -> dict[str, str]:
    api_key = os.getenv("FOOTBALL_DATA_API_KEY", "").strip()
    if not api_key:
        try:
            api_key = str(st.secrets.get("FOOTBALL_DATA_API_KEY", "")).strip()
        except Exception:
            api_key = ""
    return {"X-Auth-Token": api_key} if api_key else {}


def utc_to_ist_parts(utc_str: str) -> dict:
    """Parse ISO UTC string into Asia/Kolkata date, time, and epoch ms."""
    dt_utc = datetime.fromisoformat(utc_str.replace("Z", "+00:00"))
    dt_ist = dt_utc.astimezone(IST_TZ)
    return {
        "dt_ist": dt_ist,
        "date_ist": dt_ist.strftime("%d %b %Y"),
        "date_iso": dt_ist.strftime("%Y-%m-%d"),
        "time_ist": dt_ist.strftime("%I:%M %p IST"),
        "epoch_ms": int(dt_utc.timestamp() * 1000),
    }


def format_live_clock(status: str, utc_str: str, ht_home, api_minute) -> str:
    """Return exact API minute if available, otherwise a truthful kickoff-based half estimate."""
    if api_minute is not None:
        return f"{api_minute}'"
    if status in {"PAUSED", "HALFTIME"}:
        return "HT"
    if status not in LIVE_STATUSES:
        return status

    dt_utc = datetime.fromisoformat(utc_str.replace("Z", "+00:00"))
    elapsed_mins = max(0, int((datetime.now(timezone.utc) - dt_utc).total_seconds() // 60))
    if ht_home is None:
        half_min = max(1, min(45, elapsed_mins + 1))
        return f"~{half_min}' (1H)"
    second_half_min = max(46, min(90, elapsed_mins - 14))
    return f"~{second_half_min}' (2H)"


def _load_local_fallback() -> dict:
    if RAW_FALLBACK_JSON.exists():
        return json.loads(RAW_FALLBACK_JSON.read_text(encoding="utf-8"))
    return {"matches": []}


@st.cache_data(ttl=15, show_spinner=False)
def fetch_live_matches(season: int = 2026) -> dict:
    """Fetch La Liga matches from football-data.org with 60s cache and local JSON fallback."""
    fetched_ist = datetime.now(IST_TZ).strftime("%d %b %Y, %I:%M:%S %p IST")
    headers = _get_headers()
    if not headers:
        payload = _load_local_fallback()
        return {
            "payload": payload,
            "is_live_api": False,
            "error": "FOOTBALL_DATA_API_KEY is not configured in .env; using cached local JSON.",
            "fetched_at": fetched_ist,
        }

    try:
        resp = requests.get(
            f"{BASE_API}/competitions/PD/matches",
            headers=headers,
            params={"season": season},
            timeout=12,
        )
        resp.raise_for_status()
        return {
            "payload": resp.json(),
            "is_live_api": True,
            "error": None,
            "fetched_at": fetched_ist,
        }
    except requests.RequestException as exc:
        payload = _load_local_fallback()
        return {
            "payload": payload,
            "is_live_api": False,
            "error": f"Live API unavailable ({exc.__class__.__name__}). Showing cached local schedule.",
            "fetched_at": fetched_ist,
        }


@st.cache_data(ttl=86400, show_spinner=False)
def fetch_team_venues(season: int = 2026) -> dict[str, dict]:
    """Fetch team stadium names, coaches, and club details from /v4/competitions/PD/teams."""
    headers = _get_headers()
    if not headers:
        return {}
    try:
        resp = requests.get(
            f"{BASE_API}/competitions/PD/teams",
            headers=headers,
            params={"season": season},
            timeout=12,
        )
        resp.raise_for_status()
        result: dict[str, dict] = {}
        for t in resp.json().get("teams", []):
            norm = normalize_team_name(t.get("name", ""))
            result[norm] = {
                "venue": t.get("venue"),
                "coach": (t.get("coach") or {}).get("name"),
                "founded": t.get("founded"),
                "clubColors": t.get("clubColors"),
                "crest": t.get("crest"),
                "tla": t.get("tla"),
                "shortName": t.get("shortName") or norm,
            }
        return result
    except requests.RequestException:
        return {}


@st.cache_data(ttl=15, show_spinner=False)
def fetch_match_detail(match_id: int) -> dict:
    """Fetch detailed match record from /v4/matches/{id} with fallback to matches payload."""
    headers = _get_headers()
    if headers:
        try:
            resp = requests.get(f"{BASE_API}/matches/{match_id}", headers=headers, timeout=12)
            resp.raise_for_status()
            return {"data": resp.json(), "is_live_api": True, "error": None}
        except requests.RequestException as exc:
            err = f"Live match detail request failed ({exc.__class__.__name__})."
    else:
        err = "FOOTBALL_DATA_API_KEY missing."

    # Fallback lookup from local JSON
    fallback = _load_local_fallback()
    for m in fallback.get("matches", []):
        if m.get("id") == match_id:
            return {"data": m, "is_live_api": False, "error": err}
    return {"data": None, "is_live_api": False, "error": err}


def parse_api_matches(payload: dict, team_venues: dict[str, dict] | None = None) -> dict:
    """Split API payload into live, upcoming, and completed match lists enriched with IST & venue."""
    venues_map = team_venues or {}
    live_list, upcoming_list, finished_list = [], [], []
    now_utc = datetime.now(timezone.utc)

    for m in payload.get("matches", []):
        home_raw = (m.get("homeTeam") or {}).get("name", "")
        away_raw = (m.get("awayTeam") or {}).get("name", "")
        home_norm = normalize_team_name(home_raw)
        away_norm = normalize_team_name(away_raw)
        ist = utc_to_ist_parts(m["utcDate"])
        score = m.get("score") or {}
        ft = score.get("fullTime") or {}
        ht = score.get("halfTime") or {}
        status = m.get("status", "SCHEDULED")
        referees = [r.get("name") for r in (m.get("referees") or []) if r.get("name")]

        stadium = m.get("venue") or (venues_map.get(home_norm) or {}).get("venue")
        record = {
            "id": m.get("id"),
            "matchday": m.get("matchday"),
            "status": status,
            "utcDate": m["utcDate"],
            "date_ist": ist["date_ist"],
            "date_iso": ist["date_iso"],
            "time_ist": ist["time_ist"],
            "epoch_ms": ist["epoch_ms"],
            "is_past_kickoff": ist["dt_ist"].astimezone(timezone.utc) <= now_utc,
            "home_team": home_norm,
            "away_team": away_norm,
            "home_display": (m.get("homeTeam") or {}).get("shortName") or home_norm,
            "away_display": (m.get("awayTeam") or {}).get("shortName") or away_norm,
            "home_tla": (m.get("homeTeam") or {}).get("tla") or home_norm[:3].upper(),
            "away_tla": (m.get("awayTeam") or {}).get("tla") or away_norm[:3].upper(),
            "home_crest": (m.get("homeTeam") or {}).get("crest"),
            "away_crest": (m.get("awayTeam") or {}).get("crest"),
            "home_score": ft.get("home"),
            "away_score": ft.get("away"),
            "ht_home": ht.get("home"),
            "ht_away": ht.get("away"),
            "winner": score.get("winner"),
            "minute": m.get("minute"),
            "live_clock": format_live_clock(status, m["utcDate"], ht.get("home"), m.get("minute")),
            "stadium": stadium,
            "referee": referees[0] if referees else None,
            "competition": (m.get("competition") or {}).get("name", "La Liga"),
            "goals": m.get("goals"),
            "bookings": m.get("bookings"),
            "substitutions": m.get("substitutions"),
            "statistics": m.get("statistics"),
        }

        if status in LIVE_STATUSES:
            live_list.append(record)
        elif status in UPCOMING_STATUSES:
            upcoming_list.append(record)
        elif status == "FINISHED":
            finished_list.append(record)

    live_list.sort(key=lambda x: x["epoch_ms"])
    upcoming_list.sort(key=lambda x: x["epoch_ms"])
    finished_list.sort(key=lambda x: x["epoch_ms"], reverse=True)
    return {"live": live_list, "upcoming": upcoming_list, "finished": finished_list}
