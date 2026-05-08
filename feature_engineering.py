import pandas as pd
import json
import os

def load_weather_data():
    """Build a mapping of date -> weather condition."""
    if not os.path.exists("data/weather_history.jsonl"):
        return {}
    
    weather_map = {}
    with open("data/weather_history.jsonl", "r") as f:
        for line in f:
            item = json.loads(line)
            date = item["timestamp"].split("T")[0]
            weather_map[date] = item["weather"]["condition"]
    return weather_map

def engineer_features():
    if not os.path.exists("data/cleaned_fares.csv"):
        return

    df = pd.read_csv("data/cleaned_fares.csv")
    weather_map = load_weather_data()

    print("Building features...")
    
    # Enrich with local weather
    df['weather_condition'] = df['date'].map(weather_map).fillna("Clear")
    
    # Binary flag for rain
    rainy_keywords = ['rain', 'showers', 'storm', 'cloudy']
    df['is_rainy'] = df['weather_condition'].str.lower().apply(
        lambda x: 1 if any(kw in x for kw in rainy_keywords) else 0
    )
    
    # Binary flag for peak hours
    df['is_peak'] = df['context'].str.lower().apply(
        lambda x: 1 if 'peak' in str(x) and 'off' not in str(x) else 0
    )
    
    # Calculate difference from base fare
    base_prices = df.groupby('route')['price'].transform('min')
    df['price_diff'] = df['price'] - base_prices
    
    # Temporal features
    df['date'] = pd.to_datetime(df['date'])
    df['day_of_week'] = df['date'].dt.dayofweek
    
    df.to_csv("data/final_dataset.csv", index=False)
    print("Final dataset ready.")

if __name__ == "__main__":
    engineer_features()
