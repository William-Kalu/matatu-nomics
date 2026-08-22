"""Fetch historical and current weather data for Nairobi.

Uses the Open-Meteo API (free, no API key required) to pull hourly
temperature, precipitation, wind speed, and weather codes. Historical
data covers the full period relevant to fare analysis, and current
conditions can be queried for live predictions.
"""

import requests
import json
import os
from datetime import datetime, timedelta


# Nairobi coordinates
LAT, LON = -1.286, 36.817


# ---------------------------------------------------------------------------
# Open-Meteo helpers (no API key needed)
# ---------------------------------------------------------------------------

def fetch_historical_weather(start_date="2024-01-01", end_date=None):
    """Pull daily weather history for Nairobi from Open-Meteo archive."""
    if end_date is None:
        end_date = (datetime.now() - timedelta(days=5)).strftime("%Y-%m-%d")

    url = (
        f"https://archive-api.open-meteo.com/v1/archive?"
        f"latitude={LAT}&longitude={LON}"
        f"&start_date={start_date}&end_date={end_date}"
        f"&daily=temperature_2m_max,temperature_2m_min,temperature_2m_mean,"
        f"precipitation_sum,wind_speed_10m_max,weather_code"
        f"&timezone=Africa/Nairobi"
    )
    try:
        r = requests.get(url, timeout=30)
        r.raise_for_status()
        data = r.json()
        daily = data.get("daily", {})
        records = []
        dates = daily.get("time", [])
        for i, d in enumerate(dates):
            records.append({
                "date": d,
                "temp_max": daily["temperature_2m_max"][i],
                "temp_min": daily["temperature_2m_min"][i],
                "temp_mean": daily["temperature_2m_mean"][i],
                "precipitation_mm": daily["precipitation_sum"][i],
                "wind_speed_kmh": daily["wind_speed_10m_max"][i],
                "weather_code": daily["weather_code"][i],
            })
        return records
    except Exception as e:
        print(f"Historical weather fetch failed: {e}")
        return []


def fetch_current_weather():
    """Get today's weather from Open-Meteo forecast API."""
    url = (
        f"https://api.open-meteo.com/v1/forecast?"
        f"latitude={LAT}&longitude={LON}"
        f"&current=temperature_2m,relative_humidity_2m,precipitation,"
        f"weather_code,wind_speed_10m"
        f"&timezone=Africa/Nairobi"
    )
    try:
        r = requests.get(url, timeout=15)
        r.raise_for_status()
        data = r.json()
        current = data.get("current", {})
        return {
            "timestamp": current.get("time", datetime.now().isoformat()),
            "temp_c": current.get("temperature_2m"),
            "humidity_pct": current.get("relative_humidity_2m"),
            "precipitation_mm": current.get("precipitation"),
            "weather_code": current.get("weather_code"),
            "wind_speed_kmh": current.get("wind_speed_10m"),
        }
    except Exception as e:
        print(f"Current weather fetch failed: {e}")
        return None


def weather_code_to_condition(code):
    """Map WMO weather code to human-readable condition."""
    WMO = {
        0: "Clear", 1: "Mainly Clear", 2: "Partly Cloudy", 3: "Overcast",
        45: "Fog", 48: "Rime Fog",
        51: "Light Drizzle", 53: "Moderate Drizzle", 55: "Dense Drizzle",
        61: "Slight Rain", 63: "Moderate Rain", 65: "Heavy Rain",
        71: "Slight Snow", 73: "Moderate Snow", 75: "Heavy Snow",
        80: "Slight Showers", 81: "Moderate Showers", 82: "Violent Showers",
        95: "Thunderstorm", 96: "Thunderstorm + Hail", 99: "Thunderstorm + Heavy Hail",
    }
    return WMO.get(code, f"Unknown ({code})")


# ---------------------------------------------------------------------------
# persistence
# ---------------------------------------------------------------------------

def save_weather_history(records, path="data/weather_history.jsonl"):
    """Append weather records to the JSONL cache."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    existing_dates = set()
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                try:
                    entry = json.loads(line)
                    existing_dates.add(entry.get("date", ""))
                except json.JSONDecodeError:
                    pass

    added = 0
    with open(path, "a") as f:
        for rec in records:
            if rec["date"] not in existing_dates:
                f.write(json.dumps(rec) + "\n")
                added += 1
    return added


def save_current_weather(weather, path="data/weather_history.jsonl"):
    """Append the current weather reading."""
    if not weather:
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    date_str = weather["timestamp"][:10]
    entry = {
        "date": date_str,
        "temp_max": weather["temp_c"],
        "temp_min": weather["temp_c"],
        "temp_mean": weather["temp_c"],
        "precipitation_mm": weather["precipitation_mm"],
        "wind_speed_kmh": weather["wind_speed_kmh"],
        "weather_code": weather["weather_code"],
        "condition": weather_code_to_condition(weather["weather_code"]),
    }
    with open(path, "a") as f:
        f.write(json.dumps(entry) + "\n")
    print(f"Saved current weather: {weather['temp_c']}°C, "
          f"{weather_code_to_condition(weather['weather_code'])}")


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main():
    os.makedirs("data", exist_ok=True)

    # 1) historical archive (last ~18 months)
    print("Fetching historical weather for Nairobi...")
    history = fetch_historical_weather(start_date="2024-01-01")
    if history:
        added = save_weather_history(history)
        print(f"  {len(history)} days fetched, {added} new records added.")

    # 2) today's conditions
    print("\nFetching current weather...")
    current = fetch_current_weather()
    if current:
        save_current_weather(current)
    else:
        print("  Could not fetch current weather.")

    # 3) quick summary
    if os.path.exists("data/weather_history.jsonl"):
        with open("data/weather_history.jsonl") as f:
            total = sum(1 for _ in f)
        print(f"\nTotal weather records on file: {total}")


if __name__ == "__main__":
    main()
