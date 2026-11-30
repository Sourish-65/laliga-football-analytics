"""La Liga data preprocessing pipeline combining historical CSVs and API season data."""

import json
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"

# Maps football-data.org API team names to the historical CSV naming convention.
API_TEAM_NAME_MAP = {
    "Athletic Club": "Ath Bilbao",
    "CA Osasuna": "Osasuna",
    "Club Atlético de Madrid": "Ath Madrid",
    "Deportivo Alavés": "Alaves",
    "Elche CF": "Elche",
    "FC Barcelona": "Barcelona",
    "Getafe CF": "Getafe",
    "Girona FC": "Girona",
    "Levante UD": "Levante",
    "Málaga CF": "Malaga",
    "RC Celta de Vigo": "Celta",
    "RC Deportivo La Coruña": "La Coruna",
    "RCD Espanyol de Barcelona": "Espanol",
    "RCD Mallorca": "Mallorca",
    "Rayo Vallecano de Madrid": "Vallecano",
    "Real Betis Balompié": "Betis",
    "Real Madrid CF": "Real Madrid",
    "Real Oviedo": "Oviedo",
    "Real Racing Club de Santander": "Santander",
    "Real Sociedad de Fútbol": "Sociedad",
    "Real Valladolid CF": "Valladolid",
    "Sevilla FC": "Sevilla",
    "UD Almería": "Almeria",
    "UD Las Palmas": "Las Palmas",
    "Valencia CF": "Valencia",
    "Villarreal CF": "Villarreal",
}


def normalize_team_name(name: str) -> str:
    """Normalize an API team name to match historical CSV team names."""
    return API_TEAM_NAME_MAP.get(name, name)


def load_api_finished_matches(json_path: Path, season_label: str = "26_27") -> pd.DataFrame:
    """Load finished matches from a football-data.org JSON file into CSV-compatible columns."""
    if not json_path.exists():
        return pd.DataFrame()

    payload = json.loads(json_path.read_text(encoding="utf-8"))
    rows = []
    for match in payload.get("matches", []):
        if match.get("status") != "FINISHED":
            continue

        full_time = match.get("score", {}).get("fullTime", {})
        hg = full_time.get("home")
        ag = full_time.get("away")
        if hg is None or ag is None:
            continue

        ftr = "H" if hg > ag else ("A" if hg < ag else "D")
        rows.append(
            {
                "Div": "SP1",
                "Date": pd.to_datetime(match["utcDate"]).tz_localize(None).strftime("%Y-%m-%d"),
                "HomeTeam": normalize_team_name(match["homeTeam"]["name"]),
                "AwayTeam": normalize_team_name(match["awayTeam"]["name"]),
                "FTHG": hg,
                "FTAG": ag,
                "FTR": ftr,
                "Season": season_label,
            }
        )

    return pd.DataFrame(rows)


def load_all_matches(include_api_json: bool = True) -> pd.DataFrame:
    """Load and combine all season CSV files and optional finished API matches."""
    files = sorted(RAW_DATA_DIR.glob("*.csv"))
    if not files:
        raise FileNotFoundError("No CSV files found in data/raw!")

    frames = []
    for file in files:
        df = pd.read_csv(file)
        df["Season"] = file.stem
        frames.append(df)

    if include_api_json:
        for json_file in sorted(RAW_DATA_DIR.glob("laliga_*.json")):
            # Derive label like "26_27" from "laliga_2026_27.json"
            parts = json_file.stem.split("_")
            season_label = f"{parts[1][-2:]}_{parts[2]}" if len(parts) >= 3 else json_file.stem
            api_df = load_api_finished_matches(json_file, season_label=season_label)
            if not api_df.empty:
                frames.append(api_df)

    return pd.concat(frames, ignore_index=True)


def clean_matches(df: pd.DataFrame) -> pd.DataFrame:
    """Clean match data, parse dates consistently, and sort chronologically."""
    required = ["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "FTR"]
    df = df.dropna(subset=required).copy()

    # CSV dates are DD/MM/YY(YY), while API dates are ISO YYYY-MM-DD
    iso_mask = df["Date"].astype(str).str.match(r"^\d{4}-\d{2}-\d{2}")
    parsed_dates = pd.Series(pd.NaT, index=df.index, dtype="datetime64[ns]")
    parsed_dates.loc[iso_mask] = pd.to_datetime(df.loc[iso_mask, "Date"], format="%Y-%m-%d", errors="coerce")
    parsed_dates.loc[~iso_mask] = pd.to_datetime(df.loc[~iso_mask, "Date"], dayfirst=True, errors="coerce")
    df["Date"] = parsed_dates

    for col in ["FTHG", "FTAG", "HS", "AS", "HST", "AST", "HC", "AC", "HF", "AF", "HY", "AY", "HR", "AR"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=required)
    df = df.drop_duplicates(subset=["Date", "HomeTeam", "AwayTeam"], keep="first")
    df = df.sort_values(["Date", "HomeTeam"]).reset_index(drop=True)
    return df


def save_processed_csv(df: pd.DataFrame) -> Path:
    """Save cleaned match data to data/processed/matches_cleaned.csv."""
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    output = PROCESSED_DATA_DIR / "matches_cleaned.csv"
    df.to_csv(output, index=False)
    return output


if __name__ == "__main__":
    print("Loading La Liga datasets...")
    matches = load_all_matches(include_api_json=True)
    print("Total matches loaded:", len(matches))

    matches = clean_matches(matches)
    print("Total clean matches:", len(matches))
    print("Seasons:", matches["Season"].value_counts().sort_index().to_dict())

    output = save_processed_csv(matches)
    print("Saved successfully:", output)
