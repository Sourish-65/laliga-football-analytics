"""Purely stats-based inference utilities for the La Liga multi-model ensemble."""

import json
import os
import pickle
from pathlib import Path
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from scipy.stats import poisson

try:
    from src.data_preprocessing import normalize_team_name
    from src.feature_engineering import build_features
except ImportError:
    from data_preprocessing import normalize_team_name
    from feature_engineering import build_features

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_PATH = PROJECT_ROOT / os.getenv("MODEL_PATH", "models/xgboost_model.pkl")
DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "processed" / "matches_cleaned.csv"
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"

OUTCOME_LABELS = {
    0: "Away Win",
    1: "Draw",
    2: "Home Win",
}


def _score_matrix_to_1x2(
    lam_h: float,
    lam_a: float,
    max_goals: int = 9,
    rho: float = -0.08,
) -> np.ndarray:
    """Convert expected home/away goals into [Away, Draw, Home] probabilities."""
    goals = np.arange(max_goals + 1)
    ph = poisson.pmf(goals, lam_h)
    pa = poisson.pmf(goals, lam_a)
    mat = np.outer(ph, pa)

    if rho != 0.0:
        mat[0, 0] *= max(0.0, 1.0 - lam_h * lam_a * rho)
        mat[0, 1] *= max(0.0, 1.0 + lam_h * rho)
        mat[1, 0] *= max(0.0, 1.0 + lam_a * rho)
        mat[1, 1] *= max(0.0, 1.0 - rho)
        mat /= mat.sum()

    idx_i, idx_j = np.meshgrid(goals, goals, indexing="ij")
    probs = np.array(
        [
            mat[idx_i < idx_j].sum(),
            mat[idx_i == idx_j].sum(),
            mat[idx_i > idx_j].sum(),
        ],
        dtype=float,
    )
    probs /= probs.sum()
    return probs


def load_model(model_path: Path = DEFAULT_MODEL_PATH) -> dict:
    """Load the serialized model bundle from disk."""
    if not model_path.exists() or model_path.stat().st_size == 0:
        raise FileNotFoundError(
            f"Trained model not found or empty at {model_path}. Run src/train_model.py first."
        )
    with model_path.open("rb") as f:
        loaded = pickle.load(f)

    if isinstance(loaded, dict) and ("components" in loaded or "model" in loaded):
        return loaded

    feature_names = list(getattr(loaded.get_booster(), "feature_names", []) or [])
    return {
        "model": loaded,
        "feature_columns": feature_names,
        "validation_metrics": {},
    }


def get_available_teams(data_path: Path = DEFAULT_DATA_PATH) -> list[str]:
    """Return sorted unique team names across historical data and current season fixtures."""
    teams: set[str] = set()
    if data_path.exists():
        df = pd.read_csv(data_path, usecols=["HomeTeam", "AwayTeam"])
        teams.update(df["HomeTeam"].dropna().unique().tolist())
        teams.update(df["AwayTeam"].dropna().unique().tolist())

    for json_file in sorted(RAW_DATA_DIR.glob("laliga_*.json")):
        payload = json.loads(json_file.read_text(encoding="utf-8"))
        for match in payload.get("matches", []):
            teams.add(normalize_team_name(match["homeTeam"]["name"]))
            teams.add(normalize_team_name(match["awayTeam"]["name"]))

    return sorted(teams)


def get_upcoming_fixtures(limit: int = 40) -> list[dict]:
    """Load upcoming SCHEDULED/TIMED fixtures from the latest raw API JSON."""
    json_files = sorted(RAW_DATA_DIR.glob("laliga_*.json"))
    if not json_files:
        return []

    payload = json.loads(json_files[-1].read_text(encoding="utf-8"))
    fixtures = []
    for match in payload.get("matches", []):
        if match.get("status") not in {"SCHEDULED", "TIMED"}:
            continue
        fixtures.append(
            {
                "matchday": match.get("matchday"),
                "date": pd.to_datetime(match["utcDate"]).tz_localize(None).strftime("%Y-%m-%d"),
                "home_team": normalize_team_name(match["homeTeam"]["name"]),
                "away_team": normalize_team_name(match["awayTeam"]["name"]),
            }
        )

    fixtures.sort(key=lambda x: (x["date"], x["home_team"]))
    return fixtures[:limit]


def build_match_features(
    home_team: str,
    away_team: str,
    match_date: str | None = None,
    data_path: Path = DEFAULT_DATA_PATH,
) -> pd.Series:
    """Compute pre-match feature vector for an upcoming fixture using historical matches."""
    if not data_path.exists():
        raise FileNotFoundError(
            f"Cleaned dataset not found at {data_path}. Run src/data_preprocessing.py first."
        )
    if home_team == away_team:
        raise ValueError("Home team and away team must be different.")

    df = pd.read_csv(data_path)
    df["Date"] = pd.to_datetime(df["Date"])
    target_date = (
        pd.to_datetime(match_date).tz_localize(None)
        if match_date
        else df["Date"].max() + pd.Timedelta(days=7)
    )
    latest_season = str(df["Season"].iloc[-1]) if "Season" in df.columns and len(df) else "26_27"

    upcoming_row = pd.DataFrame(
        [
            {
                "Div": "SP1",
                "Date": target_date,
                "HomeTeam": home_team,
                "AwayTeam": away_team,
                "FTHG": np.nan,
                "FTAG": np.nan,
                "FTR": np.nan,
                "Season": latest_season,
            }
        ]
    )

    combined = pd.concat([df, upcoming_row], ignore_index=True)
    featured = build_features(combined)

    match_rows = featured[
        (featured["Date"] == target_date)
        & (featured["HomeTeam"] == home_team)
        & (featured["AwayTeam"] == away_team)
        & (featured["Target"].isna())
    ]
    if match_rows.empty:
        raise RuntimeError(f"Failed to generate features for {home_team} vs {away_team}.")
    return match_rows.iloc[-1]


def predict_match(
    home_team: str,
    away_team: str,
    match_date: str | None = None,
    bundle: dict | None = None,
    data_path: Path = DEFAULT_DATA_PATH,
) -> dict:
    """Predict match outcome and probabilities using the loaded multi-model ensemble."""
    loaded = bundle or load_model()
    row = build_match_features(home_team, away_team, match_date=match_date, data_path=data_path)

    expected_home_goals = None
    expected_away_goals = None
    component_breakdown = {}

    if "components" in loaded:
        probs = np.zeros(3, dtype=float)
        total_weight = 0.0
        for comp in loaded["components"]:
            cols = comp["features"]
            missing = [col for col in cols if col not in row.index]
            if missing:
                raise ValueError(f"Feature schema mismatch in {comp['name']}; missing: {missing}")

            X_comp = pd.DataFrame([row[cols].to_dict()])
            if comp["type"] == "poisson":
                lam_h = float(np.clip(comp["model_h"].predict(X_comp)[0], 0.1, 6.0))
                lam_a = float(np.clip(comp["model_a"].predict(X_comp)[0], 0.1, 6.0))
                expected_home_goals = round(lam_h, 2)
                expected_away_goals = round(lam_a, 2)
                comp_probs = _score_matrix_to_1x2(lam_h, lam_a, rho=comp.get("rho", -0.08))
            else:
                comp_probs = comp["model"].predict_proba(X_comp)[0]

            w = float(comp["weight"])
            probs += w * comp_probs
            total_weight += w
            component_breakdown[comp["name"]] = {
                "Home Win": round(float(comp_probs[2]), 4),
                "Draw": round(float(comp_probs[1]), 4),
                "Away Win": round(float(comp_probs[0]), 4),
            }

        probs /= total_weight
    else:
        feature_columns = loaded.get("feature_columns") or []
        X = pd.DataFrame([row[feature_columns].to_dict()])
        probs = loaded["model"].predict_proba(X)[0]

    pred_class = int(np.argmax(probs))
    return {
        "prediction": OUTCOME_LABELS.get(pred_class, "Unknown"),
        "probabilities": {
            "Home Win": float(probs[2]),
            "Draw": float(probs[1]),
            "Away Win": float(probs[0]),
        },
        "expected_goals": {
            "home": expected_home_goals,
            "away": expected_away_goals,
        },
        "model_breakdown": component_breakdown,
        "context": {
            "HomeElo": round(float(row["HomeElo"]), 1),
            "AwayElo": round(float(row["AwayElo"]), 1),
            "EloDiff": round(float(row["EloDiff"]), 1),
            "HomePoints5": round(float(row["HomePoints"]), 2),
            "AwayPoints5": round(float(row["AwayPoints"]), 2),
            "HomePoints10": round(float(row["Home10Points"]), 2),
            "AwayPoints10": round(float(row["Away10Points"]), 2),
            "HomeGoals5": round(float(row["HomeGoalsScored"]), 2),
            "AwayGoals5": round(float(row["AwayGoalsScored"]), 2),
            "HomeRestDays": int(row["HomeRestDays"]),
            "AwayRestDays": int(row["AwayRestDays"]),
        },
    }


if __name__ == "__main__":
    sample = predict_match("Real Madrid", "Getafe")
    print("Real Madrid vs Getafe ->", sample)
