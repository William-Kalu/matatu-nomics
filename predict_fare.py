"""Train and evaluate the matatu fare prediction model.

Uses a Random Forest Regressor with proper train/test split, cross-
validation, and feature importance analysis. Saves the trained model
and encoder for inference, plus evaluation charts.
"""

import pandas as pd
import numpy as np
import joblib
import os
import json
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ---------------------------------------------------------------------------
# training
# ---------------------------------------------------------------------------

def train_model():
    """Train a fare prediction model with evaluation."""
    if not os.path.exists("data/final_dataset.csv"):
        print("Error: Run feature_engineering.py first.")
        return

    df = pd.read_csv("data/final_dataset.csv")
    print(f"Training on {len(df)} records across {df['route'].nunique()} routes...")

    # encode routes
    le = LabelEncoder()
    df["route_encoded"] = le.fit_transform(df["route"])

    # feature matrix
    feature_cols = ["route_encoded", "is_peak", "is_rainy", "day_of_week", "is_weekend"]
    available = [c for c in feature_cols if c in df.columns]
    X = df[available].values
    y = df["price"].values

    # train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    print(f"  Train: {len(X_train)}, Test: {len(X_test)}")

    # train multiple models and pick the best
    models = {
        "RandomForest": RandomForestRegressor(
            n_estimators=200, max_depth=10, min_samples_leaf=3, random_state=42
        ),
        "GradientBoosting": GradientBoostingRegressor(
            n_estimators=200, max_depth=5, learning_rate=0.1, random_state=42
        ),
    }

    best_model = None
    best_mae = float("inf")
    best_name = ""

    for name, model in models.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        mae = mean_absolute_error(y_test, preds)
        print(f"  {name}: MAE = Ksh {mae:.1f}")
        if mae < best_mae:
            best_mae = mae
            best_model = model
            best_name = name

    print(f"\n  Best model: {best_name} (MAE = Ksh {best_mae:.1f})")

    # cross-validation on best model
    cv_scores = cross_val_score(best_model, X, y, cv=5, scoring="neg_mean_absolute_error")
    cv_mae = -cv_scores.mean()
    print(f"  5-fold CV MAE: Ksh {cv_mae:.1f} (+/- {cv_scores.std():.1f})")

    # full evaluation
    y_pred = best_model.predict(X_test)
    metrics = {
        "model": best_name,
        "n_samples": len(df),
        "n_routes": df["route"].nunique(),
        "mae": round(best_mae, 2),
        "rmse": round(np.sqrt(mean_squared_error(y_test, y_pred)), 2),
        "r2": round(r2_score(y_test, y_pred), 4),
        "cv_mae": round(cv_mae, 2),
        "features": available,
    }
    print(f"\n--- Evaluation ---")
    for k, v in metrics.items():
        print(f"  {k}: {v}")

    # save model + encoder
    os.makedirs("models", exist_ok=True)
    joblib.dump(best_model, "models/fare_model.pkl")
    joblib.dump(le, "models/route_encoder.pkl")
    with open("models/metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print("\nModel saved to models/")

    # feature importance
    if hasattr(best_model, "feature_importances_"):
        fi = dict(zip(available, best_model.feature_importances_))
        print("\nFeature importances:")
        for feat, imp in sorted(fi.items(), key=lambda x: -x[1]):
            print(f"  {feat}: {imp:.3f}")

    return best_model, le, metrics


# ---------------------------------------------------------------------------
# prediction
# ---------------------------------------------------------------------------

def predict_fare(route_name, is_peak=0, is_rainy=0, day_of_week=0):
    """Predict fare for a given route and conditions."""
    try:
        model = joblib.load("models/fare_model.pkl")
        le = joblib.load("models/route_encoder.pkl")

        if route_name not in le.classes_:
            print(f"Route '{route_name}' not in training data.")
            print(f"Known routes: {', '.join(sorted(le.classes_))}")
            return None

        route_encoded = le.transform([route_name])[0]
        X = [[route_encoded, is_peak, is_rainy, day_of_week, 1 if day_of_week >= 5 else 0]]
        prediction = model.predict(X)
        return round(prediction[0])
    except Exception as e:
        print(f"Prediction error: {e}")
        return None


# ---------------------------------------------------------------------------
# visualization
# ---------------------------------------------------------------------------

def plot_results(df_path="data/final_dataset.csv"):
    """Generate evaluation charts."""
    if not os.path.exists(df_path):
        return

    df = pd.read_csv(df_path)
    metrics_path = "models/metrics.json"
    metrics = {}
    if os.path.exists(metrics_path):
        with open(metrics_path) as f:
            metrics = json.load(f)

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(
        f"Matatu-nomics Model Evaluation ({metrics.get('model', '?')}, "
        f"MAE=Ksh{metrics.get('mae', '?')}, R2={metrics.get('r2', '?')})",
        fontsize=14,
    )

    # 1) fare distribution
    ax = axes[0, 0]
    ax.hist(df["price"], bins=30, color="#4CAF50", edgecolor="white", alpha=0.8)
    ax.set_xlabel("Fare (Ksh)")
    ax.set_ylabel("Count")
    ax.set_title("Fare Distribution")

    # 2) peak vs off-peak
    ax = axes[0, 1]
    peak_fares = df[df["is_peak"] == 1]["price"]
    offpeak_fares = df[df["is_peak"] == 0]["price"]
    ax.hist([offpeak_fares, peak_fares], bins=25, label=["Off-peak", "Peak"],
            color=["#4CAF50", "#FF5722"], edgecolor="white", alpha=0.8)
    ax.legend()
    ax.set_xlabel("Fare (Ksh)")
    ax.set_ylabel("Count")
    ax.set_title("Fare by Time of Day")

    # 3) rainy vs clear
    ax = axes[1, 0]
    rainy = df[df["is_rainy"] == 1]["price"]
    clear = df[df["is_rainy"] == 0]["price"]
    ax.hist([clear, rainy], bins=25, label=["Clear", "Rainy"],
            color=["#FFC107", "#2196F3"], edgecolor="white", alpha=0.8)
    ax.legend()
    ax.set_xlabel("Fare (Ksh)")
    ax.set_ylabel("Count")
    ax.set_title("Fare by Weather")

    # 4) top 15 routes by median fare
    ax = axes[1, 1]
    route_medians = df.groupby("route")["price"].median().sort_values(ascending=True)
    top15 = route_medians.tail(15)
    ax.barh(top15.index, top15.values, color="#9C27B0", alpha=0.8)
    ax.set_xlabel("Median Fare (Ksh)")
    ax.set_title("Top 15 Most Expensive Routes")

    plt.tight_layout()
    os.makedirs("visuals", exist_ok=True)
    path = "visuals/model_evaluation.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved evaluation chart to {path}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    model, le, metrics = train_model()
    plot_results()

    # demo predictions
    print("\n--- Demo Predictions ---")
    routes = ["Rongai", "Githurai", "Westlands", "Karen", "Eastleigh"]
    days = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    for route in routes:
        offpeak = predict_fare(route, is_peak=0, is_rainy=0, day_of_week=0)
        peak = predict_fare(route, is_peak=1, is_rainy=0, day_of_week=0)
        rainy_peak = predict_fare(route, is_peak=1, is_rainy=1, day_of_week=0)
        if offpeak and peak and rainy_peak:
            print(f"  {route:15s}: off-peak Ksh {offpeak}, "
                  f"peak Ksh {peak}, rainy+peak Ksh {rainy_peak}")


if __name__ == "__main__":
    main()
