"""Purely stats-based feature engineering for La Liga match outcome prediction."""

from pathlib import Path
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"

# Neutral/promoted-team priors when a team has zero historical matches.
PRIOR_STATS = [1.0, 1.4, 1.0, 0.28, 0.26, 0.46]
DEFAULT_LEAGUE_GOALS = 1.32
ELO_HOME_ADVANTAGE = 65.0
ELO_REVERSION = 0.25


def _safe_average(history: list[dict], key: str, default: float = np.nan) -> float:
    """Compute arithmetic mean of non-missing values for a stat key."""
    values = [x[key] for x in history if pd.notna(x.get(key))]
    return float(sum(values) / len(values)) if values else default


def _ewma(history: list[dict], key: str, alpha: float = 0.25, default: float = np.nan) -> float:
    """Compute exponentially weighted moving average over non-missing values."""
    values = [float(x[key]) for x in history if pd.notna(x.get(key))]
    if not values:
        return default
    avg = values[0]
    for val in values[1:]:
        avg = alpha * val + (1.0 - alpha) * avg
    return avg


def _window_stats(history: list[dict], window: int) -> list[float]:
    """Return [scored, conceded, points, win_rate, draw_rate, loss_rate] over a window."""
    recent = history[-window:]
    if not recent:
        return list(PRIOR_STATS)

    n = len(recent)
    return [
        _safe_average(recent, "scored", PRIOR_STATS[0]),
        _safe_average(recent, "conceded", PRIOR_STATS[1]),
        _safe_average(recent, "points", PRIOR_STATS[2]),
        sum(x["result"] == "W" for x in recent) / n,
        sum(x["result"] == "D" for x in recent) / n,
        sum(x["result"] == "L" for x in recent) / n,
    ]


def _diff(a: float, b: float) -> float:
    """Return a - b, propagating NaN when either operand is missing."""
    if pd.isna(a) or pd.isna(b):
        return np.nan
    return float(a - b)


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Build strictly pre-match stats features (Elo, rolling form, EWMA, venue, rest, diffs)."""
    df = df.copy()
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values(["Date", "HomeTeam"]).reset_index(drop=True)

    # Encode target where full-time goals exist (future fixtures remain NaN).
    df["Target"] = np.nan
    completed_mask = df["FTHG"].notna() & df["FTAG"].notna()
    df.loc[completed_mask, "Target"] = 0
    df.loc[completed_mask & (df["FTHG"] == df["FTAG"]), "Target"] = 1
    df.loc[completed_mask & (df["FTHG"] > df["FTAG"]), "Target"] = 2

    stat_cols = ["FTHG", "FTAG", "HS", "AS", "HST", "AST", "HC", "AC", "HY", "AY", "HR", "AR"]
    for col in stat_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        else:
            df[col] = np.nan

    team_stats: dict[str, list[dict]] = {}
    home_stats: dict[str, list[dict]] = {}
    away_stats: dict[str, list[dict]] = {}
    h2h_stats: dict[frozenset[str], list[tuple[str, str]]] = {}
    elo_ratings: dict[str, float] = {}
    last_match_date: dict[str, pd.Timestamp] = {}
    league_goals: list[float] = []

    first_season = df["Season"].iloc[0] if "Season" in df.columns and len(df) else None
    prev_season = first_season
    features: list[dict] = []

    for date, matches in df.groupby("Date", sort=True):
        # Apply season-boundary Elo mean reversion once when entering a new season.
        if "Season" in matches.columns:
            current_season = matches["Season"].iloc[0]
            if prev_season is not None and current_season != prev_season:
                for team in list(elo_ratings):
                    elo_ratings[team] = (1.0 - ELO_REVERSION) * elo_ratings[team] + ELO_REVERSION * 1500.0
            prev_season = current_season

        league_avg = sum(league_goals[-760:]) / len(league_goals[-760:]) if league_goals else DEFAULT_LEAGUE_GOALS

        for _, match in matches.iterrows():
            home = match["HomeTeam"]
            away = match["AwayTeam"]
            season = match["Season"] if "Season" in match else None

            default_elo = 1500.0 if season == first_season else 1400.0
            home_elo = elo_ratings.get(home, default_elo)
            away_elo = elo_ratings.get(away, default_elo)
            elo_diff = home_elo - away_elo
            elo_exp_home = 1.0 / (1.0 + 10.0 ** ((away_elo - (home_elo + ELO_HOME_ADVANTAGE)) / 400.0))

            home_rest = float(np.clip((date - last_match_date[home]).days, 1, 14)) if home in last_match_date else 7.0
            away_rest = float(np.clip((date - last_match_date[away]).days, 1, 14)) if away in last_match_date else 7.0

            home_hist = team_stats.get(home, [])
            away_hist = team_stats.get(away, [])
            home_5 = _window_stats(home_hist, 5)
            away_5 = _window_stats(away_hist, 5)
            home_10 = _window_stats(home_hist, 10)
            away_10 = _window_stats(away_hist, 10)

            home_venue_5 = _window_stats(home_stats.get(home, []), 5)
            away_venue_5 = _window_stats(away_stats.get(away, []), 5)
            home_venue_10 = _window_stats(home_stats.get(home, []), 10)
            away_venue_10 = _window_stats(away_stats.get(away, []), 10)

            # EWMA form
            h_ewma_sc = _ewma(home_hist, "scored", default=PRIOR_STATS[0])
            h_ewma_co = _ewma(home_hist, "conceded", default=PRIOR_STATS[1])
            h_ewma_pts = _ewma(home_hist, "points", default=PRIOR_STATS[2])
            a_ewma_sc = _ewma(away_hist, "scored", default=PRIOR_STATS[0])
            a_ewma_co = _ewma(away_hist, "conceded", default=PRIOR_STATS[1])
            a_ewma_pts = _ewma(away_hist, "points", default=PRIOR_STATS[2])

            # Attack & defence strengths relative to league average
            home_att = home_10[0] / league_avg
            away_att = away_10[0] / league_avg
            home_def = home_10[1] / league_avg
            away_def = away_10[1] / league_avg

            # Shooting, corners & discipline (NaN preserved if absent)
            h_shots = _safe_average(home_hist[-10:], "shots")
            a_shots = _safe_average(away_hist[-10:], "shots")
            h_sot = _safe_average(home_hist[-10:], "sot")
            a_sot = _safe_average(away_hist[-10:], "sot")
            h_corners = _safe_average(home_hist[-10:], "corners")
            a_corners = _safe_average(away_hist[-10:], "corners")
            h_cards = _safe_average(home_hist[-10:], "cards")
            a_cards = _safe_average(away_hist[-10:], "cards")

            # Head-to-head rates (recent 6 meetings) with neutral home/away priors
            pair = frozenset([home, away])
            previous_h2h = h2h_stats.get(pair, [])[-6:]
            if previous_h2h:
                h_wins = sum(
                    1 for old_home, res in previous_h2h
                    if (res == "W" and old_home == home) or (res == "L" and old_home == away)
                )
                a_wins = sum(
                    1 for old_home, res in previous_h2h
                    if (res == "L" and old_home == home) or (res == "W" and old_home == away)
                )
                home_h2h = h_wins / len(previous_h2h)
                away_h2h = a_wins / len(previous_h2h)
            else:
                home_h2h = 0.45
                away_h2h = 0.28

            features.append(
                {
                    # Elo ratings
                    "HomeElo": home_elo,
                    "AwayElo": away_elo,
                    "EloDiff": elo_diff,
                    "EloExpHome": elo_exp_home,

                    # Rest days
                    "HomeRestDays": home_rest,
                    "AwayRestDays": away_rest,
                    "RestDiff": home_rest - away_rest,

                    # Recent 5-match form
                    "HomeGoalsScored": home_5[0],
                    "HomeGoalsConceded": home_5[1],
                    "HomeGoalDifference": home_5[0] - home_5[1],
                    "HomePoints": home_5[2],
                    "HomeWinRate": home_5[3],
                    "HomeLossRate": home_5[5],

                    "AwayGoalsScored": away_5[0],
                    "AwayGoalsConceded": away_5[1],
                    "AwayGoalDifference": away_5[0] - away_5[1],
                    "AwayPoints": away_5[2],
                    "AwayWinRate": away_5[3],
                    "AwayLossRate": away_5[5],

                    # Recent 10-match form
                    "Home10GoalsScored": home_10[0],
                    "Home10GoalsConceded": home_10[1],
                    "Home10Points": home_10[2],
                    "Home10WinRate": home_10[3],
                    "Home10LossRate": home_10[5],

                    "Away10GoalsScored": away_10[0],
                    "Away10GoalsConceded": away_10[1],
                    "Away10Points": away_10[2],
                    "Away10WinRate": away_10[3],
                    "Away10LossRate": away_10[5],

                    # EWMA form
                    "HomeEwmaGoalsScored": h_ewma_sc,
                    "HomeEwmaGoalsConceded": h_ewma_co,
                    "HomeEwmaPoints": h_ewma_pts,
                    "AwayEwmaGoalsScored": a_ewma_sc,
                    "AwayEwmaGoalsConceded": a_ewma_co,
                    "AwayEwmaPoints": a_ewma_pts,

                    # Attack & defence strength
                    "HomeAttackStrength": home_att,
                    "AwayAttackStrength": away_att,
                    "HomeDefenceStrength": home_def,
                    "AwayDefenceStrength": away_def,

                    # Venue-specific form (5 & 10 venue matches)
                    "HomeVenueWinRate": home_venue_5[3],
                    "HomeVenuePoints": home_venue_10[2],
                    "HomeVenueGoalsScored": home_venue_10[0],
                    "HomeVenueGoalsConceded": home_venue_10[1],

                    "AwayVenueWinRate": away_venue_5[3],
                    "AwayVenuePoints": away_venue_10[2],
                    "AwayVenueGoalsScored": away_venue_10[0],
                    "AwayVenueGoalsConceded": away_venue_10[1],

                    # Shooting, corners, cards
                    "HomeShots": h_shots,
                    "AwayShots": a_shots,
                    "HomeShotsOnTarget": h_sot,
                    "AwayShotsOnTarget": a_sot,
                    "HomeCorners": h_corners,
                    "AwayCorners": a_corners,
                    "HomeCards": h_cards,
                    "AwayCards": a_cards,

                    # Head-to-head
                    "HomeH2HWinRate": home_h2h,
                    "AwayH2HWinRate": away_h2h,

                    # Explicit matchup differentials for shallow trees & linear models
                    "Points5Diff": home_5[2] - away_5[2],
                    "Points10Diff": home_10[2] - away_10[2],
                    "GoalDiff5_Diff": (home_5[0] - home_5[1]) - (away_5[0] - away_5[1]),
                    "GoalDiff10_Diff": (home_10[0] - home_10[1]) - (away_10[0] - away_10[1]),
                    "EwmaPointsDiff": h_ewma_pts - a_ewma_pts,
                    "EwmaGoalDiff": (h_ewma_sc - h_ewma_co) - (a_ewma_sc - a_ewma_co),
                    "VenuePointsDiff": home_venue_10[2] - away_venue_10[2],
                    "AttackMinusOppDef_Home": home_att - away_def,
                    "AttackMinusOppDef_Away": away_att - home_def,
                    "ShotsDiff": _diff(h_shots, a_shots),
                    "ShotsOnTargetDiff": _diff(h_sot, a_sot),
                    "CornersDiff": _diff(h_corners, a_corners),
                }
            )

        # Update histories strictly AFTER generating pre-match features for the date.
        for _, match in matches.iterrows():
            hg = match["FTHG"]
            ag = match["FTAG"]
            if pd.isna(hg) or pd.isna(ag):
                continue

            home = match["HomeTeam"]
            away = match["AwayTeam"]
            season = match["Season"] if "Season" in match else None
            default_elo = 1500.0 if season == first_season else 1400.0

            if hg > ag:
                hp, ap, hr, ar, h2h_res, act_h = 3, 0, "W", "L", "W", 1.0
            elif hg < ag:
                hp, ap, hr, ar, h2h_res, act_h = 0, 3, "L", "W", "L", 0.0
            else:
                hp, ap, hr, ar, h2h_res, act_h = 1, 1, "D", "D", "D", 0.5

            eh = elo_ratings.get(home, default_elo)
            ea = elo_ratings.get(away, default_elo)
            exp_h = 1.0 / (1.0 + 10.0 ** ((ea - (eh + ELO_HOME_ADVANTAGE)) / 400.0))
            goal_diff = abs(float(hg - ag))
            k_mult = np.log(goal_diff + 1.0) * (2.2 / ((abs(eh + ELO_HOME_ADVANTAGE - ea) * 0.001) + 2.2))
            k = 20.0 * max(1.0, float(k_mult))
            elo_ratings[home] = eh + k * (act_h - exp_h)
            elo_ratings[away] = ea + k * ((1.0 - act_h) - (1.0 - exp_h))
            last_match_date[home] = date
            last_match_date[away] = date

            h_cards_val = (
                match["HY"] + 2.0 * match["HR"]
                if pd.notna(match["HY"]) and pd.notna(match["HR"])
                else np.nan
            )
            a_cards_val = (
                match["AY"] + 2.0 * match["AR"]
                if pd.notna(match["AY"]) and pd.notna(match["AR"])
                else np.nan
            )

            team_stats.setdefault(home, []).append(
                {
                    "scored": float(hg),
                    "conceded": float(ag),
                    "points": float(hp),
                    "result": hr,
                    "shots": match["HS"],
                    "sot": match["HST"],
                    "corners": match["HC"],
                    "cards": h_cards_val,
                }
            )
            team_stats.setdefault(away, []).append(
                {
                    "scored": float(ag),
                    "conceded": float(hg),
                    "points": float(ap),
                    "result": ar,
                    "shots": match["AS"],
                    "sot": match["AST"],
                    "corners": match["AC"],
                    "cards": a_cards_val,
                }
            )
            home_stats.setdefault(home, []).append(
                {"scored": float(hg), "conceded": float(ag), "points": float(hp), "result": hr}
            )
            away_stats.setdefault(away, []).append(
                {"scored": float(ag), "conceded": float(hg), "points": float(ap), "result": ar}
            )
            h2h_stats.setdefault(frozenset([home, away]), []).append((home, h2h_res))
            league_goals.extend([float(hg), float(ag)])

    feature_df = pd.DataFrame(features)
    return pd.concat([df, feature_df], axis=1)


if __name__ == "__main__":
    input_path = PROCESSED_DATA_DIR / "matches_cleaned.csv"
    output_path = PROCESSED_DATA_DIR / "matches_features.csv"

    print("Loading cleaned dataset...")
    matches_df = pd.read_csv(input_path)
    print("Creating purely stats-based football features...")
    result = build_features(matches_df)
    result.to_csv(output_path, index=False)

    print("Feature engineering completed!")
    print("Total matches:", len(result))
    print("Total columns:", len(result.columns))
    print("Saved to:", output_path)
