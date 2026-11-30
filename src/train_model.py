"""Walk-forward benchmarking and training of a non-XGBoost multi-model ensemble."""

from pathlib import Path
import pickle
import numpy as np
import pandas as pd
from scipy.stats import poisson

from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, PoissonRegressor
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

try:
    from src.feature_engineering import build_features
except ImportError:
    from feature_engineering import build_features

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "matches_cleaned.csv"
MODEL_PATH = PROJECT_ROOT / "models" / "xgboost_model.pkl"
REPORT_PATH = PROJECT_ROOT / "reports" / "feature_importance.csv"
COMPARISON_PATH = PROJECT_ROOT / "reports" / "model_comparison.csv"

FEATURE_COLUMNS = [
    # Elo & rest
    "HomeElo",
    "AwayElo",
    "EloDiff",
    "EloExpHome",
    "HomeRestDays",
    "AwayRestDays",
    "RestDiff",

    # Recent 5-match form
    "HomeGoalsScored",
    "HomeGoalsConceded",
    "HomeGoalDifference",
    "HomePoints",
    "HomeWinRate",
    "HomeLossRate",
    "AwayGoalsScored",
    "AwayGoalsConceded",
    "AwayGoalDifference",
    "AwayPoints",
    "AwayWinRate",
    "AwayLossRate",

    # Recent 10-match form
    "Home10GoalsScored",
    "Home10GoalsConceded",
    "Home10Points",
    "Home10WinRate",
    "Home10LossRate",
    "Away10GoalsScored",
    "Away10GoalsConceded",
    "Away10Points",
    "Away10WinRate",
    "Away10LossRate",

    # EWMA form
    "HomeEwmaGoalsScored",
    "HomeEwmaGoalsConceded",
    "HomeEwmaPoints",
    "AwayEwmaGoalsScored",
    "AwayEwmaGoalsConceded",
    "AwayEwmaPoints",

    # Attack & defence strength
    "HomeAttackStrength",
    "AwayAttackStrength",
    "HomeDefenceStrength",
    "AwayDefenceStrength",

    # Venue-specific form
    "HomeVenueWinRate",
    "HomeVenuePoints",
    "HomeVenueGoalsScored",
    "HomeVenueGoalsConceded",
    "AwayVenueWinRate",
    "AwayVenuePoints",
    "AwayVenueGoalsScored",
    "AwayVenueGoalsConceded",

    # Shooting, corners, cards
    "HomeShots",
    "AwayShots",
    "HomeShotsOnTarget",
    "AwayShotsOnTarget",
    "HomeCorners",
    "AwayCorners",
    "HomeCards",
    "AwayCards",

    # Head-to-head
    "HomeH2HWinRate",
    "AwayH2HWinRate",

    # Matchup differentials
    "Points5Diff",
    "Points10Diff",
    "GoalDiff5_Diff",
    "GoalDiff10_Diff",
    "EwmaPointsDiff",
    "EwmaGoalDiff",
    "VenuePointsDiff",
    "AttackMinusOppDef_Home",
    "AttackMinusOppDef_Away",
    "ShotsDiff",
    "ShotsOnTargetDiff",
    "CornersDiff",
]

CORE_FEATURES = [
    "HomeElo", "AwayElo", "EloDiff", "EloExpHome", "RestDiff",
    "Points5Diff", "Points10Diff", "GoalDiff5_Diff", "GoalDiff10_Diff",
    "EwmaPointsDiff", "EwmaGoalDiff", "VenuePointsDiff",
    "AttackMinusOppDef_Home", "AttackMinusOppDef_Away",
    "HomeAttackStrength", "AwayAttackStrength",
    "HomeDefenceStrength", "AwayDefenceStrength",
    "HomeVenueGoalsScored", "HomeVenueGoalsConceded",
    "AwayVenueGoalsScored", "AwayVenueGoalsConceded",
    "ShotsOnTargetDiff", "CornersDiff",
    "HomeH2HWinRate", "AwayH2HWinRate",
]

MINIMAL_FEATURES = [
    "HomeElo", "AwayElo", "EloDiff", "EloExpHome",
    "EwmaPointsDiff", "EwmaGoalDiff", "VenuePointsDiff",
    "AttackMinusOppDef_Home", "AttackMinusOppDef_Away",
]

TRAIN_SEASONS = ["16_17", "17_18", "18_19", "19_20", "20_21", "21_22", "22_23", "23_24", "24_25"]
HOLDOUT_SEASON = "25_26"
VALIDATION_FOLDS = [
    (TRAIN_SEASONS[:6], "22_23"),
    (TRAIN_SEASONS[:7], "23_24"),
    (TRAIN_SEASONS[:8], "24_25"),
]

DENSE_RHO = -0.08


def score_matrix_to_1x2(
    lam_h: np.ndarray,
    lam_a: np.ndarray,
    max_goals: int = 9,
    rho: float = DENSE_RHO,
) -> np.ndarray:
    """Convert expected home/away goals into [Away, Draw, Home] probabilities via Dixon-Coles Poisson."""
    goals = np.arange(max_goals + 1)
    ph = poisson.pmf(goals[None, :], lam_h[:, None])
    pa = poisson.pmf(goals[None, :], lam_a[:, None])
    mat = ph[:, :, None] * pa[:, None, :]

    if rho != 0.0:
        mat[:, 0, 0] *= np.maximum(0.0, 1.0 - lam_h * lam_a * rho)
        mat[:, 0, 1] *= np.maximum(0.0, 1.0 + lam_h * rho)
        mat[:, 1, 0] *= np.maximum(0.0, 1.0 + lam_a * rho)
        mat[:, 1, 1] *= np.maximum(0.0, 1.0 - rho)
        mat /= mat.sum(axis=(1, 2), keepdims=True)

    idx_i, idx_j = np.meshgrid(goals, goals, indexing="ij")
    probs = np.zeros((len(lam_h), 3), dtype=float)
    probs[:, 0] = mat[:, idx_i < idx_j].sum(axis=1)
    probs[:, 1] = mat[:, idx_i == idx_j].sum(axis=1)
    probs[:, 2] = mat[:, idx_i > idx_j].sum(axis=1)
    probs /= probs.sum(axis=1, keepdims=True)
    return probs


def _build_components() -> list[dict]:
    """Define the diverse non-XGBoost model specifications and ensemble weights."""
    return [
        {
            "name": "LogisticRegression_Min9",
            "type": "classifier",
            "features": MINIMAL_FEATURES,
            "weight": 0.30,
            "builder": lambda: make_pipeline(
                SimpleImputer(strategy="median"),
                StandardScaler(),
                LogisticRegression(C=0.01, max_iter=1000),
            ),
        },
        {
            "name": "HistGradientBoosting_69",
            "type": "classifier",
            "features": FEATURE_COLUMNS,
            "weight": 0.25,
            "builder": lambda: HistGradientBoostingClassifier(
                max_iter=200,
                max_depth=2,
                learning_rate=0.03,
                l2_regularization=30.0,
                min_samples_leaf=40,
                random_state=42,
            ),
        },
        {
            "name": "PoissonGoalGLM_Core26",
            "type": "poisson",
            "features": CORE_FEATURES,
            "weight": 0.25,
            "builder": lambda: make_pipeline(
                SimpleImputer(strategy="median"),
                StandardScaler(),
                PoissonRegressor(alpha=0.25, max_iter=1000),
            ),
        },
        {
            "name": "RandomForest_Core26",
            "type": "classifier",
            "features": CORE_FEATURES,
            "weight": 0.20,
            "builder": lambda: make_pipeline(
                SimpleImputer(strategy="median"),
                RandomForestClassifier(
                    n_estimators=500,
                    max_depth=5,
                    min_samples_leaf=20,
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        },
    ]


def _fit_and_predict_component(spec: dict, train_df: pd.DataFrame, test_df: pd.DataFrame) -> tuple[dict, np.ndarray]:
    """Fit one component on train_df and return (fitted_artifacts, test_probabilities)."""
    cols = spec["features"]
    if spec["type"] == "poisson":
        model_h = spec["builder"]()
        model_a = spec["builder"]()
        model_h.fit(train_df[cols], train_df["FTHG"])
        model_a.fit(train_df[cols], train_df["FTAG"])
        lam_h = np.clip(model_h.predict(test_df[cols]), 0.1, 6.0)
        lam_a = np.clip(model_a.predict(test_df[cols]), 0.1, 6.0)
        probs = score_matrix_to_1x2(lam_h, lam_a)
        fitted = {"model_h": model_h, "model_a": model_a, "rho": DENSE_RHO}
    else:
        clf = spec["builder"]()
        clf.fit(train_df[cols], train_df["Target"])
        probs = clf.predict_proba(test_df[cols])
        fitted = {"model": clf}
    return fitted, probs


def _evaluate_predictions(y_true: np.ndarray, probs: np.ndarray) -> dict[str, float]:
    preds = np.argmax(probs, axis=1)
    return {
        "accuracy": float(accuracy_score(y_true, preds)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, preds)),
        "macro_f1": float(f1_score(y_true, preds, average="macro")),
        "log_loss": float(log_loss(y_true, probs)),
    }


def train_model() -> None:
    """Evaluate individual non-XGBoost models and ensemble, then save final bundle."""
    print("Loading La Liga dataset...")
    df = pd.read_csv(DATA_PATH)
    featured = build_features(df)
    featured = featured[featured["Target"].notna()].copy()
    featured["Target"] = featured["Target"].astype(int)

    specs = _build_components()
    all_needed = sorted({col for s in specs for col in s["features"]})
    missing = [col for col in all_needed if col not in featured.columns]
    if missing:
        raise ValueError(f"Missing feature columns: {missing}")

    print(f"Completed matches: {len(featured)} | Ensemble components: {len(specs)}")

    # 1. Walk-forward validation across 22_23, 23_24, 24_25
    component_val_probs = {s["name"]: [] for s in specs}
    val_targets = []
    for train_seasons, val_season in VALIDATION_FOLDS:
        tr = featured[featured["Season"].isin(train_seasons)]
        va = featured[featured["Season"] == val_season]
        val_targets.append(va["Target"].values)
        for spec in specs:
            _, probs = _fit_and_predict_component(spec, tr, va)
            component_val_probs[spec["name"]].append(probs)

    y_val_all = np.concatenate(val_targets)

    # 2. Untouched holdout evaluation (25_26)
    tr_pre_holdout = featured[featured["Season"].isin(TRAIN_SEASONS)]
    holdout = featured[featured["Season"] == HOLDOUT_SEASON]
    y_holdout = holdout["Target"].values
    component_ho_probs = {}
    for spec in specs:
        _, ho_probs = _fit_and_predict_component(spec, tr_pre_holdout, holdout)
        component_ho_probs[spec["name"]] = ho_probs

    # Build comparison table
    comparison_rows = []
    ens_val_probs = np.zeros((len(y_val_all), 3), dtype=float)
    ens_ho_probs = np.zeros((len(y_holdout), 3), dtype=float)

    for spec in specs:
        name = spec["name"]
        vp = np.vstack(component_val_probs[name])
        hp = component_ho_probs[name]
        ens_val_probs += spec["weight"] * vp
        ens_ho_probs += spec["weight"] * hp

        vm = _evaluate_predictions(y_val_all, vp)
        hm = _evaluate_predictions(y_holdout, hp)
        comparison_rows.append(
            {
                "Model": name,
                "Weight": spec["weight"],
                "Val_Accuracy": round(vm["accuracy"], 4),
                "Val_LogLoss": round(vm["log_loss"], 4),
                "Holdout_Accuracy": round(hm["accuracy"], 4),
                "Holdout_LogLoss": round(hm["log_loss"], 4),
                "Mean_4Yr_Accuracy": round((vm["accuracy"] * 3 + hm["accuracy"]) / 4.0, 4),
                "Mean_4Yr_LogLoss": round((vm["log_loss"] * 3 + hm["log_loss"]) / 4.0, 4),
            }
        )

    ens_vm = _evaluate_predictions(y_val_all, ens_val_probs)
    ens_hm = _evaluate_predictions(y_holdout, ens_ho_probs)
    comparison_rows.append(
        {
            "Model": "Ensemble (LR + HistGB + PoissonGLM + RF)",
            "Weight": 1.0,
            "Val_Accuracy": round(ens_vm["accuracy"], 4),
            "Val_LogLoss": round(ens_vm["log_loss"], 4),
            "Holdout_Accuracy": round(ens_hm["accuracy"], 4),
            "Holdout_LogLoss": round(ens_hm["log_loss"], 4),
            "Mean_4Yr_Accuracy": round((ens_vm["accuracy"] * 3 + ens_hm["accuracy"]) / 4.0, 4),
            "Mean_4Yr_LogLoss": round((ens_vm["log_loss"] * 3 + ens_hm["log_loss"]) / 4.0, 4),
        }
    )

    comp_df = pd.DataFrame(comparison_rows)
    COMPARISON_PATH.parent.mkdir(parents=True, exist_ok=True)
    comp_df.to_csv(COMPARISON_PATH, index=False)

    print("\n========== MODEL COMPARISON (PURE STATS, NO XGBOOST) ==========")
    print(comp_df.to_string(index=False))

    ho_preds = np.argmax(ens_ho_probs, axis=1)
    print(f"\n========== ENSEMBLE HOLDOUT ({HOLDOUT_SEASON}) ==========")
    print(
        classification_report(
            y_holdout,
            ho_preds,
            target_names=["Away(0)", "Draw(1)", "Home(2)"],
        )
    )
    print("Confusion Matrix:\n", confusion_matrix(y_holdout, ho_preds))

    # 3. Train final production ensemble on ALL completed matches
    print("\nTraining final production ensemble on all completed matches...")
    fitted_components = []
    rf_importances = None
    for spec in specs:
        fitted, _ = _fit_and_predict_component(spec, featured, featured.iloc[:1])
        fitted_components.append(
            {
                "name": spec["name"],
                "type": spec["type"],
                "features": spec["features"],
                "weight": spec["weight"],
                **fitted,
            }
        )
        if spec["name"] == "RandomForest_Core26":
            rf_model = fitted["model"].named_steps["randomforestclassifier"]
            rf_importances = pd.DataFrame(
                {"Feature": spec["features"], "Importance": rf_model.feature_importances_}
            ).sort_values("Importance", ascending=False)

    if rf_importances is not None:
        REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
        rf_importances.to_csv(REPORT_PATH, index=False)
        print("\nTop 15 Random Forest Features:")
        print(rf_importances.head(15).to_string(index=False))

    bundle = {
        "ensemble_type": "PureStats_LR_HistGB_Poisson_RF",
        "components": fitted_components,
        "feature_columns": FEATURE_COLUMNS,
        "validation_metrics": {
            "val_accuracy": ens_vm["accuracy"],
            "val_log_loss": ens_vm["log_loss"],
            "holdout_season": HOLDOUT_SEASON,
            "holdout_metrics": ens_hm,
            "mean_4yr_accuracy": (ens_vm["accuracy"] * 3 + ens_hm["accuracy"]) / 4.0,
            "mean_4yr_log_loss": (ens_vm["log_loss"] * 3 + ens_hm["log_loss"]) / 4.0,
        },
    }

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    with MODEL_PATH.open("wb") as f:
        pickle.dump(bundle, f)

    print(f"\nSaved non-XGBoost ensemble bundle to {MODEL_PATH}")


if __name__ == "__main__":
    train_model()
