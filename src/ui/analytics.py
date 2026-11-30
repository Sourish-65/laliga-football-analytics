"""Cached data, team analytics, and real model evaluation helpers for the UI."""

import json
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
)

from src.data_preprocessing import normalize_team_name
from src.feature_engineering import build_features
from src.predict import DEFAULT_DATA_PATH, RAW_DATA_DIR, get_upcoming_fixtures, load_model
from src.train_model import (
    HOLDOUT_SEASON,
    TRAIN_SEASONS,
    VALIDATION_FOLDS,
    _build_components,
    _fit_and_predict_component,
)
from src.ui.theme import fallback_crest_data_uri

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
REPORTS_DIR = PROJECT_ROOT / "reports"
LEAGUE_EMBLEM_FALLBACK = "https://crests.football-data.org/laliga.png"


@st.cache_data(show_spinner=False)
def load_cleaned_matches() -> pd.DataFrame:
    """Load processed matches dataset with parsed dates."""
    df = pd.read_csv(DEFAULT_DATA_PATH)
    df["Date"] = pd.to_datetime(df["Date"])
    return df.sort_values(["Date", "HomeTeam"]).reset_index(drop=True)


@st.cache_data(show_spinner=False)
def load_featured_matches() -> pd.DataFrame:
    """Load engineered features dataset (or compute if missing)."""
    feat_path = PROJECT_ROOT / "data" / "processed" / "matches_features.csv"
    if feat_path.exists():
        df = pd.read_csv(feat_path)
        df["Date"] = pd.to_datetime(df["Date"])
        return df.sort_values(["Date", "HomeTeam"]).reset_index(drop=True)
    return build_features(load_cleaned_matches())


@st.cache_data(show_spinner=False)
def load_team_assets() -> tuple[dict[str, dict], dict]:
    """Extract team crest URLs, short names, TLAs, and current season metadata."""
    assets: dict[str, dict] = {}
    season_meta = {
        "season_label": "2026-27",
        "current_matchday": None,
        "played": 0,
        "total": 380,
        "emblem": LEAGUE_EMBLEM_FALLBACK,
    }

    json_files = sorted(RAW_DATA_DIR.glob("laliga_*.json"))
    if json_files:
        payload = json.loads(json_files[-1].read_text(encoding="utf-8"))
        comp = payload.get("competition", {})
        if comp.get("emblem"):
            season_meta["emblem"] = comp["emblem"]
        rs = payload.get("resultSet", {})
        season_meta["played"] = rs.get("played", 0)
        season_meta["total"] = rs.get("count", 380)

        for match in payload.get("matches", []):
            if season_meta["current_matchday"] is None:
                season_meta["current_matchday"] = match.get("season", {}).get("currentMatchday")
            for side in ("homeTeam", "awayTeam"):
                t = match.get(side, {})
                norm = normalize_team_name(t.get("name", ""))
                if norm and norm not in assets:
                    assets[norm] = {
                        "crest": t.get("crest") or fallback_crest_data_uri(norm, t.get("tla")),
                        "short_name": t.get("shortName") or norm,
                        "tla": t.get("tla") or norm[:3].upper(),
                    }

    return assets, season_meta


def get_team_crest(team_name: str, assets: dict[str, dict]) -> str:
    """Return real crest URL if known, otherwise an inline SVG badge."""
    info = assets.get(team_name)
    if info and info.get("crest"):
        return info["crest"]
    return fallback_crest_data_uri(team_name)


@st.cache_data(show_spinner=False)
def get_dashboard_overview() -> dict:
    """Compute top-level KPI numbers from actual datasets and saved model bundle."""
    matches = load_cleaned_matches()
    bundle = load_model()
    assets, season_meta = load_team_assets()

    teams = sorted(set(matches["HomeTeam"]).union(set(matches["AwayTeam"])).union(set(assets.keys())))
    val_metrics = bundle.get("validation_metrics", {})

    # Latest Elo snapshot per team from featured dataset
    featured = load_featured_matches()
    latest_elo: dict[str, float] = {}
    for _, row in featured.iterrows():
        if pd.notna(row.get("HomeElo")):
            latest_elo[row["HomeTeam"]] = float(row["HomeElo"])
        if pd.notna(row.get("AwayElo")):
            latest_elo[row["AwayTeam"]] = float(row["AwayElo"])

    elo_df = (
        pd.DataFrame(
            [{"Team": k, "Elo": round(v, 1)} for k, v in latest_elo.items()]
        )
        .sort_values("Elo", ascending=False)
        .reset_index(drop=True)
    )

    outcome_counts = matches["FTR"].value_counts().to_dict()
    return {
        "total_matches": len(matches),
        "total_teams": len(teams),
        "val_accuracy": float(val_metrics.get("val_accuracy", 0.0)),
        "mean_4yr_accuracy": float(val_metrics.get("mean_4yr_accuracy", 0.0)),
        "holdout_accuracy": float(val_metrics.get("holdout_metrics", {}).get("accuracy", 0.0)),
        "feature_count": len(bundle.get("feature_columns", [])),
        "season_meta": season_meta,
        "elo_ranking": elo_df,
        "outcome_counts": outcome_counts,
        "seasons": sorted(matches["Season"].unique().tolist(), reverse=True),
    }


def _team_perspective_matches(df: pd.DataFrame, team: str) -> pd.DataFrame:
    """Return chronological match log from a single team's perspective."""
    sub = df[(df["HomeTeam"] == team) | (df["AwayTeam"] == team)].copy()
    if sub.empty:
        return pd.DataFrame()

    is_home = sub["HomeTeam"] == team
    sub["Venue"] = np.where(is_home, "Home", "Away")
    sub["Opponent"] = np.where(is_home, sub["AwayTeam"], sub["HomeTeam"])
    sub["GF"] = np.where(is_home, sub["FTHG"], sub["FTAG"]).astype(int)
    sub["GA"] = np.where(is_home, sub["FTAG"], sub["FTHG"]).astype(int)
    sub["Result"] = np.where(sub["GF"] > sub["GA"], "W", np.where(sub["GF"] == sub["GA"], "D", "L"))
    sub["Points"] = np.where(sub["Result"] == "W", 3, np.where(sub["Result"] == "D", 1, 0))
    if "HomeElo" in sub.columns and "AwayElo" in sub.columns:
        sub["Elo"] = np.where(is_home, sub["HomeElo"], sub["AwayElo"])
    return sub.sort_values("Date").reset_index(drop=True)


@st.cache_data(show_spinner=False)
def get_team_analysis(team: str, season: str = "All Seasons") -> dict:
    """Compute comprehensive team performance, venue splits, form, and Elo history."""
    featured = load_featured_matches()
    log = _team_perspective_matches(featured, team)
    if season != "All Seasons" and not log.empty:
        log = log[log["Season"] == season].reset_index(drop=True)

    if log.empty:
        return {"empty": True}

    def _agg(sub: pd.DataFrame) -> dict:
        n = len(sub)
        if n == 0:
            return {"matches": 0, "wins": 0, "draws": 0, "losses": 0, "gf": 0, "ga": 0, "pts": 0, "win_pct": 0.0, "ppg": 0.0, "gf_pg": 0.0, "ga_pg": 0.0}
        wins = int((sub["Result"] == "W").sum())
        draws = int((sub["Result"] == "D").sum())
        losses = int((sub["Result"] == "L").sum())
        gf = int(sub["GF"].sum())
        ga = int(sub["GA"].sum())
        pts = int(sub["Points"].sum())
        return {
            "matches": n,
            "wins": wins,
            "draws": draws,
            "losses": losses,
            "gf": gf,
            "ga": ga,
            "gd": gf - ga,
            "pts": pts,
            "win_pct": round(wins / n * 100.0, 1),
            "ppg": round(pts / n, 2),
            "gf_pg": round(gf / n, 2),
            "ga_pg": round(ga / n, 2),
        }

    overall = _agg(log)
    home_stats = _agg(log[log["Venue"] == "Home"])
    away_stats = _agg(log[log["Venue"] == "Away"])
    recent_10 = log.tail(10).iloc[::-1][["Date", "Season", "Venue", "Opponent", "GF", "GA", "Result", "Points"]].copy()
    recent_10["Date"] = recent_10["Date"].dt.strftime("%Y-%m-%d")
    recent_10["Score"] = recent_10["GF"].astype(str) + " - " + recent_10["GA"].astype(str)

    elo_series = log[["Date", "Elo"]].dropna().copy() if "Elo" in log.columns else pd.DataFrame()

    return {
        "empty": False,
        "overall": overall,
        "home": home_stats,
        "away": away_stats,
        "recent_form": log["Result"].tail(5).tolist(),
        "recent_matches": recent_10[["Date", "Season", "Venue", "Opponent", "Score", "Result"]],
        "elo_series": elo_series,
    }


@st.cache_data(show_spinner=False)
def get_match_comparison(home_team: str, away_team: str) -> dict:
    """Gather head-to-head stats, venue splits, and recent form for two teams."""
    featured = load_featured_matches()
    h2h = featured[
        ((featured["HomeTeam"] == home_team) & (featured["AwayTeam"] == away_team))
        | ((featured["HomeTeam"] == away_team) & (featured["AwayTeam"] == home_team))
    ].sort_values("Date")

    home_wins = 0
    away_wins = 0
    draws = 0
    for _, r in h2h.iterrows():
        if r["FTHG"] == r["FTAG"]:
            draws += 1
        elif (r["HomeTeam"] == home_team and r["FTHG"] > r["FTAG"]) or (
            r["AwayTeam"] == home_team and r["FTAG"] > r["FTHG"]
        ):
            home_wins += 1
        else:
            away_wins += 1

    home_log = _team_perspective_matches(featured, home_team)
    away_log = _team_perspective_matches(featured, away_team)

    home_last10 = home_log.tail(10)
    away_last10 = away_log.tail(10)
    home_venue10 = home_log[home_log["Venue"] == "Home"].tail(10)
    away_venue10 = away_log[away_log["Venue"] == "Away"].tail(10)

    def _safe_mean(df_sub: pd.DataFrame, col: str) -> float:
        return round(float(df_sub[col].mean()), 2) if len(df_sub) else 0.0

    # Latest pre-match attacking/defensive strength from featured rows
    def _latest_strength(team: str) -> tuple[float, float, float]:
        rows = featured[(featured["HomeTeam"] == team) | (featured["AwayTeam"] == team)]
        if rows.empty:
            return 1.0, 1.0, 4.0
        last = rows.iloc[-1]
        if last["HomeTeam"] == team:
            sot = last["HomeShotsOnTarget"] if pd.notna(last.get("HomeShotsOnTarget")) else 4.0
            return float(last["HomeAttackStrength"]), float(last["HomeDefenceStrength"]), float(sot)
        sot = last["AwayShotsOnTarget"] if pd.notna(last.get("AwayShotsOnTarget")) else 4.0
        return float(last["AwayAttackStrength"]), float(last["AwayDefenceStrength"]), float(sot)

    h_att, h_def, h_sot = _latest_strength(home_team)
    a_att, a_def, a_sot = _latest_strength(away_team)

    h2h_recent = h2h.tail(5).iloc[::-1][["Date", "Season", "HomeTeam", "AwayTeam", "FTHG", "FTAG"]].copy()
    if not h2h_recent.empty:
        h2h_recent["Date"] = h2h_recent["Date"].dt.strftime("%Y-%m-%d")
        h2h_recent["Score"] = h2h_recent["FTHG"].astype(int).astype(str) + " - " + h2h_recent["FTAG"].astype(int).astype(str)
        h2h_recent = h2h_recent[["Date", "Season", "HomeTeam", "Score", "AwayTeam"]]

    return {
        "h2h_total": len(h2h),
        "h2h_home_wins": home_wins,
        "h2h_draws": draws,
        "h2h_away_wins": away_wins,
        "h2h_recent": h2h_recent,
        "home_form": home_log["Result"].tail(5).tolist(),
        "away_form": away_log["Result"].tail(5).tolist(),
        "metrics": {
            "Avg Goals Scored (Last 10)": (_safe_mean(home_last10, "GF"), _safe_mean(away_last10, "GF")),
            "Avg Goals Conceded (Last 10)": (_safe_mean(home_last10, "GA"), _safe_mean(away_last10, "GA")),
            "Venue Goals Scored (Last 10)": (_safe_mean(home_venue10, "GF"), _safe_mean(away_venue10, "GF")),
            "Venue PPG (Last 10)": (_safe_mean(home_venue10, "Points"), _safe_mean(away_venue10, "Points")),
            "Attack Strength": (round(h_att, 2), round(a_att, 2)),
            "Defence Ratio (lower better)": (round(h_def, 2), round(a_def, 2)),
            "Shots on Target / Match": (round(h_sot, 2), round(a_sot, 2)),
        },
    }


@st.cache_data(show_spinner=False)
def get_season_matches(season: str) -> pd.DataFrame:
    """Return actual played matches for a historical season."""
    matches = load_cleaned_matches()
    sub = matches[matches["Season"] == season].copy()
    sub["DateStr"] = sub["Date"].dt.strftime("%Y-%m-%d")
    return sub


def predict_historical_match(home_team: str, away_team: str, season: str) -> dict | None:
    """Run the saved ensemble on the exact pre-match feature row of a historical fixture."""
    featured = load_featured_matches()
    rows = featured[
        (featured["Season"] == season)
        & (featured["HomeTeam"] == home_team)
        & (featured["AwayTeam"] == away_team)
    ]
    if rows.empty:
        return None

    row = rows.iloc[-1]
    bundle = load_model()
    from src.predict import _score_matrix_to_1x2, OUTCOME_LABELS

    probs = np.zeros(3, dtype=float)
    total_w = 0.0
    xg_home, xg_away = None, None
    breakdown = {}
    for comp in bundle["components"]:
        X_comp = pd.DataFrame([row[comp["features"]].to_dict()])
        if comp["type"] == "poisson":
            lh = float(np.clip(comp["model_h"].predict(X_comp)[0], 0.1, 6.0))
            la = float(np.clip(comp["model_a"].predict(X_comp)[0], 0.1, 6.0))
            xg_home, xg_away = round(lh, 2), round(la, 2)
            cp = _score_matrix_to_1x2(lh, la, rho=comp.get("rho", -0.08))
        else:
            cp = comp["model"].predict_proba(X_comp)[0]
        w = float(comp["weight"])
        probs += w * cp
        total_w += w
        breakdown[comp["name"]] = {
            "Home Win": round(float(cp[2]), 4),
            "Draw": round(float(cp[1]), 4),
            "Away Win": round(float(cp[0]), 4),
        }

    probs /= total_w
    pred_class = int(np.argmax(probs))
    actual_map = {"H": "Home Win", "D": "Draw", "A": "Away Win"}
    return {
        "prediction": OUTCOME_LABELS.get(pred_class, "Unknown"),
        "probabilities": {
            "Home Win": float(probs[2]),
            "Draw": float(probs[1]),
            "Away Win": float(probs[0]),
        },
        "expected_goals": {"home": xg_home, "away": xg_away},
        "model_breakdown": breakdown,
        "actual": {
            "date": pd.to_datetime(row["Date"]).strftime("%Y-%m-%d"),
            "score": f"{int(row['FTHG'])} - {int(row['FTAG'])}",
            "result": actual_map.get(str(row["FTR"]), "Unknown"),
        },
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


@st.cache_data(show_spinner="Computing real evaluation metrics...")
def get_model_evaluation_details() -> dict:
    """Compute real walk-forward and holdout classification reports & confusion matrices."""
    featured = load_featured_matches()
    featured = featured[featured["Target"].notna()].copy()
    featured["Target"] = featured["Target"].astype(int)

    specs = _build_components()

    # Walk-forward evaluation (22_23, 23_24, 24_25)
    val_probs_total = []
    val_targets_total = []
    for train_seasons, val_season in VALIDATION_FOLDS:
        tr = featured[featured["Season"].isin(train_seasons)]
        va = featured[featured["Season"] == val_season]
        fold_probs = np.zeros((len(va), 3), dtype=float)
        for spec in specs:
            _, cp = _fit_and_predict_component(spec, tr, va)
            fold_probs += spec["weight"] * cp
        val_probs_total.append(fold_probs)
        val_targets_total.append(va["Target"].values)

    y_val = np.concatenate(val_targets_total)
    p_val = np.vstack(val_probs_total)

    # Holdout evaluation (25_26)
    tr_pre = featured[featured["Season"].isin(TRAIN_SEASONS)]
    ho = featured[featured["Season"] == HOLDOUT_SEASON]
    p_ho = np.zeros((len(ho), 3), dtype=float)
    for spec in specs:
        _, cp = _fit_and_predict_component(spec, tr_pre, ho)
        p_ho += spec["weight"] * cp
    y_ho = ho["Target"].values

    def _summarize(y_true: np.ndarray, probs: np.ndarray) -> dict:
        preds = np.argmax(probs, axis=1)
        labels = ["Away Win", "Draw", "Home Win"]
        report = classification_report(
            y_true, preds, labels=[0, 1, 2], target_names=labels, output_dict=True, zero_division=0
        )
        report_rows = []
        for lbl in labels:
            row = report[lbl]
            report_rows.append(
                {
                    "Class": lbl,
                    "Precision": round(row["precision"], 4),
                    "Recall": round(row["recall"], 4),
                    "F1-Score": round(row["f1-score"], 4),
                    "Support": int(row["support"]),
                }
            )
        cm = confusion_matrix(y_true, preds, labels=[0, 1, 2])
        return {
            "accuracy": float(accuracy_score(y_true, preds)),
            "balanced_accuracy": float(balanced_accuracy_score(y_true, preds)),
            "macro_f1": float(f1_score(y_true, preds, average="macro", zero_division=0)),
            "log_loss": float(log_loss(y_true, probs)),
            "report_df": pd.DataFrame(report_rows),
            "confusion_matrix": cm,
            "labels": labels,
        }

    comp_path = REPORTS_DIR / "model_comparison.csv"
    fi_path = REPORTS_DIR / "feature_importance.csv"
    return {
        "holdout": _summarize(y_ho, p_ho),
        "walk_forward": _summarize(y_val, p_val),
        "model_comparison": pd.read_csv(comp_path) if comp_path.exists() else pd.DataFrame(),
        "feature_importance": pd.read_csv(fi_path) if fi_path.exists() else pd.DataFrame(),
    }


@st.cache_data(show_spinner=False)
def get_upcoming_predictions(
    limit: int = 10,
    fixtures_override: tuple[tuple[int | str | None, str, str, str, str], ...] | None = None,
) -> pd.DataFrame:
    """Batch-predict the next upcoming La Liga fixtures in a single feature pass."""
    if fixtures_override:
        fixtures = [
            {"matchday": md, "date": dt_iso, "time_ist": t_ist, "home_team": ht, "away_team": at}
            for md, dt_iso, t_ist, ht, at in fixtures_override[:limit]
        ]
    else:
        fixtures = get_upcoming_fixtures(limit=limit)
    if not fixtures:
        return pd.DataFrame()

    df = load_cleaned_matches()
    latest_season = str(df["Season"].iloc[-1]) if "Season" in df.columns and len(df) else "26_27"
    future_rows = pd.DataFrame(
        [
            {
                "Div": "SP1",
                "Date": pd.to_datetime(f.get("date") or f.get("date_iso")).tz_localize(None),
                "HomeTeam": f["home_team"],
                "AwayTeam": f["away_team"],
                "FTHG": np.nan,
                "FTAG": np.nan,
                "FTR": np.nan,
                "Season": latest_season,
            }
            for f in fixtures
        ]
    )

    combined = pd.concat([df, future_rows], ignore_index=True)
    featured = build_features(combined)
    pending = featured[featured["Target"].isna()].copy()
    if pending.empty:
        return pd.DataFrame()

    bundle = load_model()
    from src.predict import OUTCOME_LABELS, _score_matrix_to_1x2

    meta_lookup = {
        (
            pd.to_datetime(f.get("date") or f.get("date_iso")).strftime("%Y-%m-%d"),
            f["home_team"],
            f["away_team"],
        ): (f.get("matchday", "-"), f.get("time_ist", ""))
        for f in fixtures
    }

    rows = []
    for _, row in pending.iterrows():
        probs = np.zeros(3, dtype=float)
        total_w = 0.0
        xg_h, xg_a = None, None
        for comp in bundle["components"]:
            X_comp = pd.DataFrame([row[comp["features"]].to_dict()])
            if comp["type"] == "poisson":
                lh = float(np.clip(comp["model_h"].predict(X_comp)[0], 0.1, 6.0))
                la = float(np.clip(comp["model_a"].predict(X_comp)[0], 0.1, 6.0))
                xg_h, xg_a = lh, la
                cp = _score_matrix_to_1x2(lh, la, rho=comp.get("rho", -0.08))
            else:
                cp = comp["model"].predict_proba(X_comp)[0]
            w = float(comp["weight"])
            probs += w * cp
            total_w += w
        probs /= total_w

        pred_label = OUTCOME_LABELS[int(np.argmax(probs))]
        date_str = pd.to_datetime(row["Date"]).strftime("%Y-%m-%d")
        md_val, time_val = meta_lookup.get((date_str, row["HomeTeam"], row["AwayTeam"]), ("-", ""))
        sort_time = (
            pd.to_datetime(time_val.replace(" IST", ""), format="%I:%M %p", errors="coerce").strftime("%H:%M")
            if time_val
            else "00:00"
        )
        rows.append(
            {
                "_sort": f"{date_str} {sort_time}",
                "MD": md_val,
                "Date": date_str,
                "Kickoff (IST)": time_val or "-",
                "Home Team": row["HomeTeam"],
                "Away Team": row["AwayTeam"],
                "Prediction": pred_label,
                "Home Win": f"{probs[2]:.1%}",
                "Draw": f"{probs[1]:.1%}",
                "Away Win": f"{probs[0]:.1%}",
                "xG": f"{xg_h:.2f} - {xg_a:.2f}" if xg_h is not None else "-",
            }
        )

    out_df = pd.DataFrame(rows).sort_values(["_sort", "Home Team"]).drop(columns=["_sort"]).reset_index(drop=True)
    return out_df


@st.cache_data(show_spinner=False)
def get_historical_match_stats(season: str, home_team: str, away_team: str) -> dict | None:
    """Retrieve official recorded full-time match statistics from matches_cleaned.csv."""
    matches = load_cleaned_matches()
    sub = matches[
        (matches["Season"] == season)
        & (matches["HomeTeam"] == home_team)
        & (matches["AwayTeam"] == away_team)
    ]
    if sub.empty:
        return None
    row = sub.iloc[-1]

    def _opt_int(col: str):
        val = row.get(col)
        return int(val) if pd.notna(val) else None

    stats_pairs = [
        ("Total Shots", _opt_int("HS"), _opt_int("AS")),
        ("Shots on Target", _opt_int("HST"), _opt_int("AST")),
        ("Corners", _opt_int("HC"), _opt_int("AC")),
        ("Fouls", _opt_int("HF"), _opt_int("AF")),
        ("Yellow Cards", _opt_int("HY"), _opt_int("AY")),
        ("Red Cards", _opt_int("HR"), _opt_int("AR")),
    ]
    available_stats = [(lbl, h, a) for lbl, h, a in stats_pairs if h is not None and a is not None]
    return {
        "date": pd.to_datetime(row["Date"]).strftime("%d %b %Y"),
        "season": season,
        "home_team": home_team,
        "away_team": away_team,
        "home_score": int(row["FTHG"]),
        "away_score": int(row["FTAG"]),
        "ht_home": _opt_int("HTHG"),
        "ht_away": _opt_int("HTAG"),
        "ftr": str(row["FTR"]),
        "stats": available_stats,
    }
