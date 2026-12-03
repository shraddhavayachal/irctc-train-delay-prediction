"""Train, benchmark, and export supervised ML models for IRCTC train delay prediction."""

from pathlib import Path
import json
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from generate_dataset import generate_dataset

CATEGORICAL_FEATURES = ["route", "train_type", "season", "weather"]
NUMERIC_FEATURES = [
    "day_of_week",
    "is_weekend",
    "departure_hour",
    "is_peak_hour",
    "distance_km",
    "num_stops",
    "route_congestion",
    "departure_delay_min",
]
TARGET_COLUMN = "arrival_delay_min"


def build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ]
    )


def evaluate_models(df: pd.DataFrame, models_dir: Path, outputs_dir: Path) -> dict:
    X = df[CATEGORICAL_FEATURES + NUMERIC_FEATURES]
    y = df[TARGET_COLUMN]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    candidates = {
        "Ridge Regression": Ridge(alpha=1.0),
        "Random Forest": RandomForestRegressor(
            n_estimators=180, max_depth=14, min_samples_leaf=2, random_state=42, n_jobs=-1
        ),
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=220, learning_rate=0.06, max_depth=4, random_state=42
        ),
    }

    results = {}
    best_name = None
    best_r2 = -np.inf
    best_pipeline = None
    best_preds = None

    for name, estimator in candidates.items():
        pipe = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("model", estimator),
            ]
        )
        cv_r2 = cross_val_score(pipe, X_train, y_train, cv=5, scoring="r2").mean()
        pipe.fit(X_train, y_train)
        preds = np.clip(pipe.predict(X_test), 0.0, None)

        mae = float(mean_absolute_error(y_test, preds))
        rmse = float(np.sqrt(mean_squared_error(y_test, preds)))
        r2 = float(r2_score(y_test, preds))

        results[name] = {
            "cv_r2": round(float(cv_r2), 4),
            "test_mae_min": round(mae, 2),
            "test_rmse_min": round(rmse, 2),
            "test_r2": round(r2, 4),
        }
        print(
            f"{name:18s} | CV R2: {cv_r2:.4f} | Test R2: {r2:.4f} | "
            f"MAE: {mae:.2f} min | RMSE: {rmse:.2f} min"
        )

        if r2 > best_r2:
            best_r2 = r2
            best_name = name
            best_pipeline = pipe
            best_preds = preds

    # Save best model & metrics
    models_dir.mkdir(parents=True, exist_ok=True)
    outputs_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipeline, models_dir / "delay_predictor.joblib")

    summary = {"best_model": best_name, "benchmarks": results}
    (outputs_dir / "metrics.json").write_text(json.dumps(summary, indent=2))

    # Plot 1: Actual vs Predicted
    plt.figure(figsize=(7.5, 5.2))
    plt.scatter(y_test, best_preds, alpha=0.45, color="#1B365D", edgecolors="none", s=24)
    max_val = max(float(y_test.max()), float(best_preds.max()))
    plt.plot([0, max_val], [0, max_val], "--", color="#D14836", linewidth=1.8, label="Ideal Prediction")
    plt.xlabel("Actual Arrival Delay (minutes)", fontsize=10.5)
    plt.ylabel("Predicted Arrival Delay (minutes)", fontsize=10.5)
    plt.title(
        f"IRCTC Delay Prediction — {best_name} (R² = {results[best_name]['test_r2']:.3f}, "
        f"MAE = {results[best_name]['test_mae_min']:.2f} min)",
        fontsize=11,
        fontweight="bold",
    )
    plt.legend()
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(outputs_dir / "actual_vs_predicted.png", dpi=150)
    plt.close()

    # Plot 2: Feature Importance (for tree-based winners)
    model_step = best_pipeline.named_steps["model"]
    if hasattr(model_step, "feature_importances_"):
        feature_names = best_pipeline.named_steps["preprocessor"].get_feature_names_out()
        cleaned_names = [n.replace("num__", "").replace("cat__", "") for n in feature_names]
        importances = model_step.feature_importances_
        top_idx = np.argsort(importances)[-10:]

        plt.figure(figsize=(7.8, 4.8))
        plt.barh(
            [cleaned_names[i] for i in top_idx],
            importances[top_idx],
            color="#2B6CB0",
        )
        plt.xlabel("Relative Feature Importance", fontsize=10.5)
        plt.title(f"Top 10 Delay Drivers ({best_name})", fontsize=11, fontweight="bold")
        plt.grid(axis="x", alpha=0.25)
        plt.tight_layout()
        plt.savefig(outputs_dir / "feature_importance.png", dpi=150)
        plt.close()

    return summary


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    data_path = root / "data" / "irctc_train_delays.csv"
    if not data_path.exists():
        data_path.parent.mkdir(parents=True, exist_ok=True)
        df = generate_dataset()
        df.to_csv(data_path, index=False)
    else:
        df = pd.read_csv(data_path)

    summary = evaluate_models(df, root / "models", root / "outputs")
    print(f"\nSaved best model: {summary['best_model']}")


if __name__ == "__main__":
    main()
