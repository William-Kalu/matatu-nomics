import pandas as pd
import requests
import zipfile
import io
import os

def download_gtfs():
    """Download Nairobi transit data from Digital Transport for Africa."""
    print("Fetching GTFS network data...")
    url = "https://gitlab.com/digitaltransport/data/africa/nairobi/-/raw/master/Data/GTFS.zip"
    
    headers = {'User-Agent': 'Mozilla/5.0'}
    try:
        r = requests.get(url, headers=headers)
        r.raise_for_status()
    except requests.exceptions.RequestException as e:
        print(f"Network error: {e}")
        return

    try:
        with zipfile.ZipFile(io.BytesIO(r.content)) as z:
            if not os.path.exists("data/gtfs"):
                os.makedirs("data/gtfs")
            z.extractall("data/gtfs")
        print("Network files extracted.")
    except zipfile.BadZipFile:
        print("Error: Downloaded file is corrupt.")

def load_routes():
    """Extract and map route info for the NLP processor."""
    try:
        routes = pd.read_csv("data/gtfs/routes.txt")
        print(f"Loaded {len(routes)} routes.")
        
        # Create route name-to-number mapping
        mapping = routes[["route_short_name", "route_long_name"]].drop_duplicates()
        mapping.to_csv("data/route_mapping.csv", index=False)
        
        # Save unique route list
        route_list = routes['route_short_name'].unique()
        pd.Series(route_list).to_csv("data/route_list.csv", index=False)
        print("Route metadata updated.")
        
    except Exception as e:
        print(f"File processing error: {e}")
        
    except FileNotFoundError:
        print("Error: GTFS files not found. Please ensure download was successful.")
    except Exception as e:
        print(f"An error occurred: {e}")

if __name__ == "__main__":
    if not os.path.exists("data"):
        os.makedirs("data")
    download_gtfs()
    load_routes()
