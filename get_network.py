"""Fetch and analyze Nairobi's matatu network from GTFS data.

Downloads the Digital Matatus GTFS feed for Nairobi, then computes
route-level statistics: stop counts, trip frequencies, estimated
distances from shape geometries, and peak-hour service intensity.
Results are cached locally so subsequent runs are instant.
"""

import pandas as pd
import numpy as np
import requests
import zipfile
import io
import os
import json
from math import radians, sin, cos, sqrt, atan2


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def haversine(lat1, lon1, lat2, lon2):
    """Distance in km between two points on Earth."""
    R = 6371.0
    dlat = radians(lat2 - lat1)
    dlon = radians(lon2 - lon1)
    a = sin(dlat / 2) ** 2 + cos(radians(lat1)) * cos(radians(lat2)) * sin(dlon / 2) ** 2
    return R * 2 * atan2(sqrt(a), sqrt(1 - a))


# ---------------------------------------------------------------------------
# GTFS download
# ---------------------------------------------------------------------------

GTFS_URL = "https://gitlab.com/digitaltransport/data/africa/nairobi/-/raw/master/Data/GTFS.zip"

def download_gtfs(force=False):
    """Download the Nairobi GTFS zip and extract to data/gtfs/."""
    dest = "data/gtfs"
    if os.path.exists(dest) and not force:
        print("GTFS files already present — skipping download.")
        return

    print("Downloading GTFS feed from Digital Transport for Africa...")
    headers = {"User-Agent": "Mozilla/5.0"}
    try:
        r = requests.get(GTFS_URL, headers=headers, timeout=60)
        r.raise_for_status()
    except requests.exceptions.RequestException as e:
        print(f"Download failed: {e}")
        return

    os.makedirs(dest, exist_ok=True)
    try:
        with zipfile.ZipFile(io.BytesIO(r.content)) as z:
            z.extractall(dest)
        print(f"Extracted {len(os.listdir(dest))} files to {dest}/")
    except zipfile.BadZipFile:
        print("Error: downloaded file is not a valid zip archive.")


# ---------------------------------------------------------------------------
# GTFS analysis
# ---------------------------------------------------------------------------

def load_tables():
    """Load the key GTFS tables as DataFrames."""
    base = "data/gtfs"
    routes = pd.read_csv(f"{base}/routes.txt")
    trips = pd.read_csv(f"{base}/trips.txt")
    stops = pd.read_csv(f"{base}/stops.txt")
    stop_times = pd.read_csv(f"{base}/stop_times.txt")
    shapes = pd.read_csv(f"{base}/shapes.txt")
    frequencies = pd.read_csv(f"{base}/frequencies.txt") if os.path.exists(f"{base}/frequencies.txt") else None
    return routes, trips, stops, stop_times, shapes, frequencies


def compute_route_stats(routes, trips, stop_times, stops, shapes, frequencies):
    """Build a per-route statistics DataFrame."""
    stats = []

    # trips per route
    trip_counts = trips.groupby("route_id").size().rename("num_trips")

    # stops per route (via stop_times → trips)
    st = stop_times.merge(trips[["trip_id", "route_id"]], on="trip_id", how="left")
    stops_per_route = st.groupby("route_id")["stop_id"].nunique().rename("num_stops")

    # shape distance per route (km)
    route_shapes = trips[["route_id", "shape_id"]].drop_duplicates()
    shape_dists = {}
    for sid, grp in shapes.groupby("shape_id"):
        pts = grp.sort_values("shape_pt_sequence")
        dist = 0.0
        for i in range(1, len(pts)):
            dist += haversine(
                pts.iloc[i - 1]["shape_pt_lat"], pts.iloc[i - 1]["shape_pt_lon"],
                pts.iloc[i]["shape_pt_lat"], pts.iloc[i]["shape_pt_lon"],
            )
        shape_dists[sid] = dist

    route_shapes["distance_km"] = route_shapes["shape_id"].map(shape_dists)
    avg_dist = route_shapes.groupby("route_id")["distance_km"].mean().rename("distance_km")

    # frequency analysis (peak vs off-peak headways)
    peak_info = None
    if frequencies is not None:
        freq = frequencies.copy()
        freq["start_h"] = pd.to_datetime(freq["start_time"], format="%H:%M:%S").dt.hour
        freq["end_h"] = pd.to_datetime(freq["end_time"], format="%H:%M:%S").dt.hour
        freq["is_peak"] = ((freq["start_h"] >= 6) & (freq["end_h"] <= 9)) | \
                          ((freq["start_h"] >= 16) & (freq["end_h"] <= 21))
        peak_headway = freq[freq["is_peak"]].groupby("trip_id")["headway_secs"].mean()
        offpeak_headway = freq[~freq["is_peak"]].groupby("trip_id")["headway_secs"].mean()

        # map trip_id → route_id
        trip_route = trips.set_index("trip_id")["route_id"]
        peak_by_route = peak_headway.groupby(trip_route).mean().rename("peak_headway_sec")
        offpeak_by_route = offpeak_headway.groupby(trip_route).mean().rename("offpeak_headway_sec")
        peak_info = pd.merge(peak_by_route, offpeak_by_route, left_index=True, right_index=True, how="outer")

    # assemble
    route_names = routes.set_index("route_id")[["route_short_name", "route_long_name"]]
    result = route_names.join(trip_counts).join(stops_per_route).join(avg_dist)
    if peak_info is not None:
        result = result.join(peak_info)

    result = result.fillna(0).reset_index()
    return result


def compute_stop_stats(stops, stop_times, trips):
    """Per-stop statistics: how many routes and trips serve each stop."""
    st = stop_times.merge(trips[["trip_id", "route_id"]], on="trip_id", how="left")
    stop_routes = st.groupby("stop_id").agg(
        num_routes=("route_id", "nunique"),
        num_trips=("trip_id", "nunique"),
    ).reset_index()
    return stops.merge(stop_routes, on="stop_id", how="left").fillna(0)


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main():
    download_gtfs()
    print("\nLoading GTFS tables...")
    routes, trips, stops, stop_times, shapes, frequencies = load_tables()
    print(f"  {len(routes)} routes, {len(trips)} trips, "
          f"{len(stops)} stops, {len(stop_times)} stop times, "
          f"{len(shapes)} shape points")

    print("\nComputing route statistics...")
    route_stats = compute_route_stats(routes, trips, stop_times, stops, shapes, frequencies)
    os.makedirs("data", exist_ok=True)
    route_stats.to_csv("data/route_stats.csv", index=False)
    print(f"  Saved data/route_stats.csv ({len(route_stats)} routes)")

    print("\nComputing stop statistics...")
    stop_stats = compute_stop_stats(stops, stop_times, trips)
    stop_stats.to_csv("data/stop_stats.csv", index=False)
    print(f"  Saved data/stop_stats.csv ({len(stop_stats)} stops)")

    # quick summary
    print("\n--- Network Summary ---")
    print(f"  Total routes:        {len(route_stats)}")
    print(f"  Total stops:         {len(stops)}")
    print(f"  Total trips:         {len(trips)}")
    print(f"  Avg stops/route:     {route_stats['num_stops'].mean():.1f}")
    print(f"  Avg trips/route:     {route_stats['num_trips'].mean():.1f}")
    if "distance_km" in route_stats.columns:
        print(f"  Avg route distance:  {route_stats['distance_km'].mean():.1f} km")
    if "peak_headway_sec" in route_stats.columns:
        print(f"  Peak headway:        {route_stats['peak_headway_sec'].mean()/60:.0f} min avg")
        print(f"  Off-peak headway:    {route_stats['offpeak_headway_sec'].mean()/60:.0f} min avg")

    # also rebuild the legacy route_mapping.csv so downstream scripts still work
    mapping = routes[["route_short_name", "route_long_name"]].drop_duplicates()
    mapping.to_csv("data/route_mapping.csv", index=False)
    route_list = routes["route_short_name"].unique()
    pd.Series(route_list).to_csv("data/route_list.csv", index=False)
    print("\nRoute mapping files updated.")


if __name__ == "__main__":
    main()
