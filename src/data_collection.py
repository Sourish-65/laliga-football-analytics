"""Data collection utilities for fetching LaLiga match data."""

import os
import json
from pathlib import Path
from dotenv import load_dotenv
import requests

load_dotenv()

RAW_DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"
API_KEY = os.getenv("FOOTBALL_DATA_API_KEY", "")
BASE_URL = "https://api.football-data.org/v4/competitions/PD/matches"


def fetch_laliga_matches(season: int | None = None) -> dict:
    """Fetch LaLiga match data from the configured football data API."""
    headers = {"X-Auth-Token": API_KEY} if API_KEY else {}
    params = {"season": season} if season is not None else {}
    response = requests.get(BASE_URL, headers=headers, params=params, timeout=30)
    response.raise_for_status()
    return response.json()


def save_raw_data(filename: str, content: str) -> Path:
    """Save raw match data to data/raw."""
    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    output_path = RAW_DATA_DIR / filename
    output_path.write_text(content, encoding="utf-8")
    return output_path


if __name__ == "__main__":
    print("Fetching La Liga match data...")

    try:
        data = fetch_laliga_matches(season=2026)

        filename = "laliga_2026_27.json"

        save_raw_data(
            filename,
            json.dumps(data, indent=4)
        )

        print("Data collected successfully!")
        print("Total matches:", len(data.get("matches", [])))
        print("Saved to:", RAW_DATA_DIR / filename)

    except requests.exceptions.RequestException as e:
        print("API Error:", e)
