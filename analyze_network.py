"""Analyze and visualize the Nairobi matatu network from GTFS data.

Generates charts showing route density, stop connectivity, frequency
patterns, and an interactive Folium map of the full network.
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import folium
import json
import os


def load_gtfs():
    """Load GTFS tables."""
    base = "data/gtfs"
    routes = pd.read_csv(f"{base}/routes.txt")
    trips = pd.read_csv(f"{base}/trips.txt")
    stops = pd.read_csv(f"{base}/stops.txt")
    stop_times = pd.read_csv(f"{base}/stop_times.txt")
    shapes = pd.read_csv(f"{base}/shapes.txt")
    return routes, trips, stops, stop_times, shapes


def build_route_shapes(trips, shapes):
    """Group shape points by route for map plotting."""
    route_shapes = trips[["route_id", "shape_id"]].drop_duplicates()
    route_geo = {}
    for _, row in route_shapes.iterrows():
        rid = row["route_id"]
        sid = row["shape_id"]
        pts = shapes[shapes["shape_id"] == sid].sort_values("shape_pt_sequence")
        coords = list(zip(pts["shape_pt_lat"], pts["shape_pt_lon"]))
        if rid not in route_geo:
            route_geo[rid] = []
        route_geo[rid].append(coords)
    return route_geo


# ---------------------------------------------------------------------------
# Charts
# ---------------------------------------------------------------------------

def plot_network_stats(routes, trips, stops, stop_times):
    """Generate static charts of network characteristics."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("Nairobi Matatu Network Analysis", fontsize=14)

    # 1) stops per route (top 20)
    ax = axes[0, 0]
    st = stop_times.merge(trips[["trip_id", "route_id"]], on="trip_id")
    stops_per_route = st.groupby("route_id")["stop_id"].nunique().sort_values(ascending=False)
    route_names = routes.set_index("route_id")["route_short_name"]
    stops_per_route.index = stops_per_route.index.map(lambda x: route_names.get(x, str(x)))
    stops_per_route.head(20).plot.barh(ax=ax, color="#4CAF50", alpha=0.8)
    ax.set_xlabel("Number of Stops")
    ax.set_title("Top 20 Routes by Stop Count")

    # 2) trips per route (top 20)
    ax = axes[0, 1]
    trip_counts = trips.groupby("route_id").size().sort_values(ascending=False)
    trip_counts.index = trip_counts.index.map(lambda x: route_names.get(x, str(x)))
    trip_counts.head(20).plot.barh(ax=ax, color="#FF9800", alpha=0.8)
    ax.set_xlabel("Number of Trips")
    ax.set_title("Top 20 Routes by Trip Count")

    # 3) stop density heatmap (lat/lon scatter)
    ax = axes[1, 0]
    ax.scatter(stops["stop_lon"], stops["stop_lat"], s=2, alpha=0.3, c="#2196F3")
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_title(f"Stop Locations ({len(stops)} stops)")
    ax.set_aspect("equal")

    # 4) trip frequency distribution
    ax = axes[1, 1]
    freq = pd.read_csv("data/gtfs/frequencies.txt")
    freq["start_h"] = pd.to_datetime(freq["start_time"], format="%H:%M:%S").dt.hour
    headway_by_hour = freq.groupby("start_h")["headway_secs"].mean() / 60
    headway_by_hour.plot.bar(ax=ax, color="#9C27B0", alpha=0.8)
    ax.set_xlabel("Hour of Day")
    ax.set_ylabel("Avg Headway (min)")
    ax.set_title("Service Frequency by Hour")
    ax.invert_yaxis()

    plt.tight_layout()
    os.makedirs("visuals", exist_ok=True)
    plt.savefig("visuals/network_analysis.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved visuals/network_analysis.png")


# ---------------------------------------------------------------------------
# Interactive map
# ---------------------------------------------------------------------------

def build_network_map(trips, stops, shapes):
    """Build an interactive Folium map of the matatu network."""
    nairobi_center = [-1.286, 36.817]
    m = folium.Map(location=nairobi_center, zoom_start=12, tiles="CartoDB positron")

    route_geo = build_route_shapes(trips, shapes)

    # color palette for routes
    colors = [
        "#e6194b", "#3cb44b", "#4363d8", "#f58231", "#911eb4",
        "#42d4f4", "#f032e6", "#bfef45", "#fabed4", "#469990",
        "#dcbeff", "#9A6324", "#fffac8", "#800000", "#aaffc3",
        "#808000", "#ffd8b1", "#000075", "#a9a9a9", "#ffffff",
    ]

    # plot route shapes
    route_ids = sorted(route_geo.keys())
    for i, rid in enumerate(route_ids):
        color = colors[i % len(colors)]
        route_name = rid
        for segment in route_geo[rid]:
            if len(segment) > 1:
                folium.PolyLine(
                    segment,
                    color=color,
                    weight=2,
                    opacity=0.7,
                    popup=folium.Popup(route_name, max_width=150),
                ).add_to(m)

    # plot stops
    stop_group = folium.FeatureGroup(name="Stops", show=True)
    for _, stop in stops.iterrows():
        folium.CircleMarker(
            [stop["stop_lat"], stop["stop_lon"]],
            radius=2,
            color="#2196F3",
            fill=True,
            fill_opacity=0.6,
            popup=folium.Popup(
                f"<b>{stop['stop_name']}</b><br>ID: {stop['stop_id']}",
                max_width=200,
            ),
        ).add_to(stop_group)
    stop_group.add_to(m)

    folium.LayerControl().add_to(m)

    os.makedirs("visuals", exist_ok=True)
    m.save("visuals/network_map.html")
    print("Saved visuals/network_map.html")
    return m


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main():
    print("Loading GTFS data...")
    routes, trips, stops, stop_times, shapes = load_gtfs()
    print(f"  {len(routes)} routes, {len(stops)} stops, {len(shapes)} shape points")

    print("\nGenerating network charts...")
    plot_network_stats(routes, trips, stops, stop_times)

    print("\nBuilding interactive network map...")
    build_network_map(trips, stops, shapes)

    print("\nDone! Open visuals/network_map.html in a browser.")


if __name__ == "__main__":
    main()
