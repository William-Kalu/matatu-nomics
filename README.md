# Matatu-nomics: Nairobi Fare Prediction Engine

Matatu-nomics is a data science project designed to predict public transport (matatu) fares in Nairobi, Kenya. Since matatu fares are unregulated and fluctuate based on weather, traffic, and time of day, this project builds a machine learning model to provide transparency for commuters.

## Project Architecture

1.  **Network Mapping (`get_network.py`)**: Parses Digital Matatus GTFS data to map routes and stops.
2.  **Data Collection (`scrape_fares.py`)**: Gathers fare mentions from news snippets and manual entries.
3.  **Weather Enrichment (`get_weather.py`)**: Fetches real-time weather data for Nairobi.
4.  **NLP Processing (`nlp_processor.py`)**: Extracts route/price pairs from messy text using regex.
5.  **Feature Engineering (`feature_engineering.py`)**: Correlates fares with weather and peak-hour conditions.
6.  **Predictive Modeling (`predict_fare.py`)**: Trains a Random Forest model to estimate future fares.

## Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/yourusername/matatu-nomics.git
   cd matatu-nomics
   ```

2. Create a virtual environment and install dependencies:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: .\venv\Scripts\activate
   pip install -r requirements.txt
   ```

## Usage

Run the pipeline in order:

1. Map the network: `python get_network.py`
2. Fetch weather: `python get_weather.py`
3. Collect fares: `python scrape_fares.py`
4. Clean and engineer data: `python nlp_processor.py` && `python feature_engineering.py`
5. Train and predict: `python predict_fare.py`

## Data Sources
- [Digital Matatus](https://digitalmatatus.com/)
- [Digital Transport for Africa](https://digitaltransport4africa.org/)
- Public News & Social Media snippets

## License
MIT
