"""Process raw fare entries into a clean, ML-ready dataset.

Reads raw_fares.jsonl (from scrape_fares.py), matches routes against
the GTFS route list, and writes cleaned_fares.csv.
"""

import pandas as pd
import re
import json
import os


def load_route_keywords():
    """Load route keywords from the GTFS route mapping for fuzzy matching."""
    if not os.path.exists("data/route_mapping.csv"):
        return []

    df = pd.read_csv("data/route_mapping.csv")
    keywords = set()

    for name in df["route_long_name"].dropna():
        parts = re.split(r"[-/,]", name)
        for p in parts:
            p = p.strip().lower()
            if len(p) > 3:
                keywords.add(p)

    for num in df["route_short_name"].astype(str):
        keywords.add(num.strip().lower())

    return list(keywords)


def extract_route_and_price(text, route_keywords):
    """Try to pull a route name and price out of freeform text."""
    price_match = re.search(r"(?:ksh|sh)\s?(\d{2,4})", text.lower())
    price = int(price_match.group(1)) if price_match else None

    found_route = None
    text_lower = text.lower()
    for kw in route_keywords:
        if kw in text_lower:
            found_route = kw
            break

    return found_route, price


def process_raw_fares():
    """Clean raw_fares.jsonl into cleaned_fares.csv."""
    keywords = load_route_keywords()
    if not keywords:
        print("No route mapping found -- run get_network.py first.")
        return

    if not os.path.exists("data/raw_fares.jsonl"):
        print("No raw_fares.jsonl found -- run scrape_fares.py first.")
        return

    print("Processing raw fare data...")
    clean_records = []

    with open("data/raw_fares.jsonl") as f:
        for line in f:
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                continue

            route = item.get("route")
            price = item.get("price")

            if not route or not price:
                context = item.get("context", "")
                e_route, e_price = extract_route_and_price(context, keywords)
                route = route or e_route
                price = price or e_price

            if route and price and 10 <= price <= 600:
                clean_records.append({
                    "route": str(route).strip(),
                    "price": int(price),
                    "date": item.get("date", ""),
                    "context": item.get("context", ""),
                    "source": item.get("source", ""),
                    "is_peak": item.get("is_peak", 0),
                    "is_rainy": item.get("is_rainy", 0),
                })

    df = pd.DataFrame(clean_records)

    if df.empty:
        print("No valid records found.")
        return

    # drop exact duplicates
    before = len(df)
    df = df.drop_duplicates()
    after = len(df)

    os.makedirs("data", exist_ok=True)
    df.to_csv("data/cleaned_fares.csv", index=False)
    print(f"Cleaned {before} records -> {after} unique -> data/cleaned_fares.csv")

    # quick summary
    print(f"\n  Routes represented: {df['route'].nunique()}")
    print(f"  Price range: Ksh {df['price'].min()} -- {df['price'].max()}")
    print(f"  Date range: {df['date'].min()} to {df['date'].max()}")


if __name__ == "__main__":
    process_raw_fares()
