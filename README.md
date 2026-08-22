# Matatu-nomics: Nairobi Fare Prediction Engine

Every morning, millions of Nairobians step into a matatu and pay whatever the tout asks -- there's no meter, no app, no regulation. Fares spike when it rains, during rush hour, and whenever fuel prices tick up. This project tries to answer a simple question: *what should a matatu ride actually cost?*

## What's Inside

This is a full data pipeline that scrapes fare data, pulls weather and transit network info, trains a machine learning model, and spits out fare predictions. It's not just a model -- it's the whole data engineering stack that feeds it.

| Script | What it does |
|--------|-------------|
| `get_network.py` | Downloads Nairobi's GTFS transit feed, computes per-route stats (stop counts, trip frequencies, distances) |
| `get_weather.py` | Pulls historical + current weather from Open-Meteo (no API key needed) |
| `scrape_fares.py` | Collects fare data from news scraping + a seed dataset of 46 known routes |
| `nlp_processor.py` | Cleans raw fare entries, matches routes against GTFS, writes ML-ready CSV |
| `feature_engineering.py` | Merges weather, adds temporal features (peak, weekend, rush hour), distance bands |
| `predict_fare.py` | Trains Random Forest + Gradient Boosting, evaluates with MAE/RMSE/R2, saves model |
| `analyze_network.py` | Generates network visualizations and an interactive Folium map |

## The Data

- **GTFS Feed**: 136 routes, 4,285 stops, 36,484 shape points from [Digital Matatus](https://digitalmatatus.com/)
- **Weather**: Historical archive from Open-Meteo covering 2024-present
- **Fares**: 46 routes across Nairobi, with observations under peak, off-peak, and rainy conditions
- **Known routes**: Rongai, Ngong, Kikuyu, Thika, Githurai, Eastleigh, Karen, and 39 more

## Quick Start

```bash
# clone
git clone https://github.com/William-Kalu/matatu-nomics.git
cd matatu_nomics

# setup
python -m venv venv
source venv/bin/activate   # Windows: .\venv\Scripts\activate
pip install -r requirements.txt

# run the full pipeline
python get_network.py
python get_weather.py
python scrape_fares.py
python nlp_processor.py
python feature_engineering.py
python predict_fare.py

# visualize the network
python analyze_network.py
```

## How the Model Works

The prediction model uses a **Random Forest Regressor** trained on features like:
- Route identity (encoded from GTFS)
- Peak hour flag (6-9 AM, 4-7 PM)
- Rainy weather flag
- Day of week / weekend indicator

Training uses an 80/20 train/test split with 5-fold cross-validation. The model compares Random Forest against Gradient Boosting and picks whichever achieves lower MAE.

**Sample predictions:**

| Route | Off-peak | Peak | Rainy + Peak |
|-------|----------|------|--------------|
| Rongai | Ksh 150 | Ksh 200 | Ksh 230 |
| Githurai | Ksh 60 | Ksh 100 | Ksh 110 |
| Karen | Ksh 100 | Ksh 150 | Ksh 170 |

## Project Structure

```
matatu_nomics/
  get_network.py          # GTFS download + route analysis
  get_weather.py          # Open-Meteo weather data
  scrape_fares.py         # Fare collection (news + seed data)
  nlp_processor.py        # Text cleaning + route matching
  feature_engineering.py  # Feature merge + derivation
  predict_fare.py         # ML training + evaluation
  analyze_network.py      # Visualizations + network map
  requirements.txt
  data/
    gtfs/                 # Digital Matatus GTFS feed
    raw_fares.jsonl       # Raw fare observations
    weather_history.jsonl # Historical weather cache
  models/
    fare_model.pkl        # Trained prediction model
    route_encoder.pkl     # Route label encoder
  visuals/
    network_analysis.png  # Network stats charts
    network_map.html      # Interactive Folium map
    model_evaluation.png  # Model performance charts
```

## Data Sources

- [Digital Matatus](https://digitalmatatus.com/) -- GTFS transit feed for Nairobi
- [Open-Meteo](https://open-meteo.com/) -- Free historical weather API
- News articles and social media for fare data points

## License

MIT
