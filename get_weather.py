import requests
import json
import os
from datetime import datetime

# Get your API key at https://openweathermap.org/api
API_KEY = "YOUR_API_KEY_HERE" 

def get_weather_api():
    """Live weather from OpenWeatherMap."""
    if API_KEY == "YOUR_API_KEY_HERE":
        return None
        
    url = f"http://api.openweathermap.org/data/2.5/weather?q=Nairobi,ke&appid={API_KEY}&units=metric"
    try:
        r = requests.get(url)
        data = r.json()
        return {
            "temp": data["main"]["temp"],
            "condition": data["weather"][0]["main"],
            "description": data["weather"][0]["description"],
            "humidity": data["main"]["humidity"]
        }
    except Exception as e:
        print(f"API Error: {e}")
        return None

def get_weather_fallback():
    """Scrape wttr.in if API is not available."""
    url = "https://wttr.in/Nairobi?format=j1"
    try:
        r = requests.get(url)
        data = r.json()
        current = data["current_condition"][0]
        return {
            "temp": current["temp_C"],
            "condition": current["weatherDesc"][0]["value"]
        }
    except Exception:
        return None

def save_weather(weather_data):
    if not weather_data:
        return
    
    entry = {
        "timestamp": datetime.now().isoformat(),
        "weather": weather_data
    }
    
    with open("data/weather_history.jsonl", "a") as f:
        f.write(json.dumps(entry) + "\n")
    print(f"Saved weather: {weather_data['temp']}°C, {weather_data['condition']}")

if __name__ == "__main__":
    if not os.path.exists("data"):
        os.makedirs("data")
        
    # Try API first, then fallback
    weather = get_weather_api()
    if not weather:
        weather = get_weather_fallback()
    
    if weather:
        save_weather(weather)
    else:
        print("Weather update failed.")
