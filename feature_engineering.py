"""Engineer features for the fare prediction model.

Takes cleaned_fares.csv and weather_history.jsonl, merges them by date,
and adds derived features: day of week, is_weekend, is_rush_hour,
distance category, and a log-transformed fare. Outputs final_dataset.csv.
"""

import pandas as pd
import json
import os


def load_weather_map(path="data/weather_history.jsonl"):
    """Build date -> weather condition mapping."""
    if not os.path.exists(path):
        return {}

    weather_map = {}
    with open(path) as f:
        for line in f:
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                continue
            date = item.get("date", "")
            code = item.get("weather_code", 0)
            precip = item.get("precipitation_mm", 0)
            temp = item.get("temp_mean", 20)

            if precip and precip > 0.5:
                condition = "Rainy"
            elif code in (51, 53, 55, 61, 63, 65, 80, 81, 82, 95, 96, 99):
                condition = "Rainy"
            elif code in (0, 1):
                condition = "Clear"
            else:
                condition = "Cloudy"

            weather_map[date] = {
                "condition": condition,
                "precipitation_mm": precip,
                "temp_mean": temp,
            }
    return weather_map


# Distance categories based on typical Nairobi matatu fare bands
DISTANCE_BANDS = {
    "short": {"max_fare": 40, "label": "< 5 km (estate to CBD)"},
    "medium": {"max_fare": 80, "label": "5-15 km (suburb to CBD)"},
    "long": {"max_fare": 150, "label": "15-30 km (outer suburbs)"},
    "extra_long": {"max_fare": 600, "label": "> 30 km (satellite towns)"},
}


def fare_to_distance_band(price):
    """Map a fare to a distance category."""
    if price <= 40:
        return "short"
    elif price <= 80:
        return "medium"
    elif price <= 150:
        return "long"
    return "extra_long"


def engineer_features():
    """Merge weather, add derived features, write final_dataset.csv."""
    if not os.path.exists("data/cleaned_fares.csv"):
        print("No cleaned_fares.csv -- run nlp_processor.py first.")
        return

    df = pd.read_csv("data/cleaned_fares.csv")
    weather_map = load_weather_map()

    print(f"Engineering features for {len(df)} records...")

    # merge weather by date
    df["date"] = pd.to_datetime(df["date"], errors="coerce").dt.strftime("%Y-%m-%d")
    df["weather_condition"] = df["date"].map(
        lambda d: weather_map.get(d, {}).get("condition", "Unknown")
    )
    df["precipitation_mm"] = df["date"].map(
        lambda d: weather_map.get(d, {}).get("precipitation_mm", 0)
    )
    df["temp_mean"] = df["date"].map(
        lambda d: weather_map.get(d, {}).get("temp_mean", 20)
    )

    # if is_peak / is_rainy not already set, derive from context
    if "is_peak" not in df.columns or df["is_peak"].sum() == 0:
        df["is_peak"] = df["context"].str.lower().apply(
            lambda x: 1 if any(w in str(x) for w in ["peak", "rush", "morning", "evening"]) else 0
        )
    if "is_rainy" not in df.columns or df["is_rainy"].sum() == 0:
        rainy_kw = ["rain", "showers", "storm", "drizzle"]
        df["is_rainy"] = df.apply(
            lambda r: 1 if (
                any(kw in str(r["context"]).lower() for kw in rainy_kw)
                or r["weather_condition"] == "Rainy"
            ) else 0,
            axis=1,
        )

    # temporal features
    dates = pd.to_datetime(df["date"], errors="coerce")
    df["day_of_week"] = dates.dt.dayofweek
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
    df["month"] = dates.dt.month

    # rush hour proxy (6-9 AM, 4-7 PM)
    df["is_rush_hour"] = df["context"].str.lower().apply(
        lambda x: 1 if any(w in str(x) for w in ["peak", "rush", "morning", "evening"]) else 0
    )

    # distance band
    df["distance_band"] = df["price"].apply(fare_to_distance_band)

    # price relative to route median
    route_medians = df.groupby("route")["price"].transform("median")
    df["price_vs_route_median"] = df["price"] - route_medians

    # log fare for skewed distributions
    import numpy as np
    df["log_price"] = np.log1p(df["price"])

    os.makedirs("data", exist_ok=True)
    df.to_csv("data/final_dataset.csv", index=False)
    print(f"Final dataset: {len(df)} rows, {len(df.columns)} columns.")
    print(f"  Routes: {df['route'].nunique()}")
    print(f"  Price range: Ksh {df['price'].min()} -- {df['price'].max()}")
    print(f"  Peak records: {df['is_peak'].sum()}")
    print(f"  Rainy records: {df['is_rainy'].sum()}")
    print(f"  Distance bands: {df['distance_band'].value_counts().to_dict()}")


if __name__ == "__main__":
    engineer_features()
