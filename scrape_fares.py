"""Scrape and collect matatu fare data for Nairobi routes.

Fare data comes from multiple sources:
  1. News article snippets mentioning specific route fares
  2. Manual entries from commuters
  3. A seed dataset of well-known Nairobi matatu fares (baseline)

Nairobi matatu fares are notoriously unregulated -- they spike during
rain, rush hour, and fuel price hikes. The more data points we collect,
the better our ML model can learn these patterns.
"""

import requests
from bs4 import BeautifulSoup
import json
import os
import re
import random
from datetime import datetime
from pathlib import Path


RAW_FARES_PATH = Path("data/raw_fares.jsonl")


# Seed dataset: well-known Nairobi matatu fares (base rates)
# These are the "normal" off-peak fares from city centre to major estates.
# Source: Kenya commuter forums, Nairobi radar, personal knowledge.

SEED_DATA = [
    # (route, base_fare, peak_fare, rain_surge, context)
    ("Rongai", 150, 200, 30, "Long distance via Langata"),
    ("Ngong", 100, 150, 20, "Western suburbs"),
    ("Kikuyu", 100, 150, 20, "Kiambu county"),
    ("Ruaka", 80, 120, 15, "Kiambu county"),
    ("Kiambu", 80, 120, 15, "Kiambu road"),
    ("Thika", 80, 120, 15, "Thika road corridor"),
    ("Githurai", 60, 100, 10, "High-density estate"),
    ("Roysambu", 50, 80, 10, "Thika road"),
    ("Kasarani", 50, 80, 10, "Thika road"),
    ("Mwiki", 50, 80, 10, "Outer Kasarani"),
    ("Kahawa", 50, 80, 10, "Beyond Kasarani"),
    ("Embakasi", 40, 60, 10, "Eastlands"),
    ("Umoja", 40, 60, 10, "Eastlands"),
    ("Dandora", 40, 60, 10, "Eastlands"),
    ("Kayole", 40, 60, 10, "Eastlands"),
    ("Pipeline", 40, 60, 10, "Mombasa road"),
    ("Utawala", 50, 80, 10, "Eastern bypass"),
    ("Kitengela", 100, 150, 20, "Southern corridor"),
    ("Athi River", 80, 120, 15, "Mombasa road"),
    ("Syokimau", 80, 120, 15, "Mombasa road"),
    ("Imara Daima", 40, 60, 10, "Mombasa road"),
    ("South B", 30, 50, 10, "Near CBD"),
    ("South C", 30, 50, 10, "Near CBD"),
    ("Langata", 50, 80, 10, "Southern suburbs"),
    ("Karen", 100, 150, 20, "Affluent western"),
    ("Westlands", 30, 50, 10, "CBD fringe"),
    ("Kawangware", 40, 60, 10, "Western"),
    ("Dagoretti", 40, 60, 10, "Western"),
    ("Uthiru", 50, 80, 10, "Kiambu road"),
    ("Limuru", 100, 150, 20, "Kiambu county"),
    ("Kiserian", 100, 150, 20, "Southern"),
    ("Nairobi West", 30, 50, 10, "Near CBD"),
    ("Madaraka", 30, 50, 10, "Near CBD"),
    ("Eastleigh", 20, 30, 5, "CBD adjacent"),
    ("Huruma", 30, 50, 10, "Mathare valley"),
    ("Kariobangi", 30, 50, 10, "North-east"),
    ("Donholm", 30, 50, 10, "Eastlands"),
    ("Buruburu", 30, 50, 10, "Eastlands"),
    ("Zimmerman", 60, 100, 10, "Thika road"),
    ("Juja", 80, 120, 15, "Thika road"),
    ("Ruiru", 70, 110, 15, "Thika road"),
    ("Baba Dogo", 30, 50, 10, "Northern"),
    ("Korogocho", 30, 50, 10, "Mathare area"),
    ("Komarocks", 40, 60, 10, "Eastlands"),
    ("JKIA", 50, 80, 10, "Airport access"),
    ("Mlolongo", 80, 120, 15, "Mombasa road"),
]


def generate_seed_fares():
    """Generate a synthetic but realistic fare dataset from known base rates.

    Creates multiple observations per route across different weather and
    time-of-day conditions, simulating what we'd see in real data over
    several weeks of collection.
    """
    random.seed(42)
    records = []
    base_date = datetime(2026, 3, 1)

    for route, base, peak, rain_surge, ctx in SEED_DATA:
        for day_offset in range(0, 60, 3):
            date = base_date.replace(day=1 + day_offset % 28)
            is_rainy = random.random() < 0.3
            is_peak = random.random() < 0.4

            price = base
            if is_peak:
                price = peak + random.randint(-10, 10)
            if is_rainy:
                price += rain_surge + random.randint(-5, 5)

            price += random.randint(-5, 5)
            price = max(20, price)

            condition = "Peak" if is_peak else "Off-peak"
            weather = "Rainy" if is_rainy else "Clear"
            records.append({
                "route": route,
                "price": price,
                "date": date.strftime("%Y-%m-%d"),
                "source": "Seed Data",
                "context": f"{condition}, {weather} -- {ctx}",
                "is_peak": is_peak,
                "is_rainy": is_rainy,
            })

    return records


# News scraping

def scrape_fare_news():
    """Search for Nairobi matatu fare news articles."""
    print("Searching news for fare reports...")
    queries = [
        "Nairobi matatu fares increase 2026",
        "Kenya public transport fare hike 2026",
        "Nairobi matatu fares rainy season",
    ]

    snippets = []
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36"
        )
    }

    for q in queries:
        try:
            url = f"https://www.google.com/search?q={q.replace(' ', '+')}&num=5"
            r = requests.get(url, headers=headers, timeout=10)
            if r.status_code == 200:
                soup = BeautifulSoup(r.text, "html.parser")
                for div in soup.find_all("div", class_="BNeawe s3v9rd AP7Wnd"):
                    text = div.get_text()
                    if "ksh" in text.lower() or "fare" in text.lower():
                        snippets.append(text)
        except Exception:
            pass

    return snippets


def parse_snippets(snippets):
    """Extract route/price pairs from news snippets."""
    records = []
    for text in snippets:
        prices = re.findall(r"(?:ksh|sh)\s*(\d{2,4})", text.lower())
        words = re.findall(r"\b([A-Z][a-z]+(?:\s[A-Z][a-z]+)*)\b", text)

        if prices and words:
            for price_str in prices[:3]:
                price = int(price_str)
                if 20 <= price <= 500:
                    records.append({
                        "route": words[0],
                        "price": price,
                        "date": datetime.now().strftime("%Y-%m-%d"),
                        "source": "News Scrape",
                        "context": text[:120],
                    })
    return records


# Manual entry

def add_manual_fare(route, price, context="Manual entry"):
    """Add a single fare data point."""
    os.makedirs("data", exist_ok=True)
    record = {
        "route": route,
        "price": price,
        "date": datetime.now().strftime("%Y-%m-%d"),
        "source": "Manual",
        "context": context,
    }
    with open(RAW_FARES_PATH, "a") as f:
        f.write(json.dumps(record) + "\n")
    print(f"Added: {route} -- Ksh {price}")


# CLI

def main():
    os.makedirs("data", exist_ok=True)

    print("=== Matatu Fare Collector ===")
    print("1. Generate seed dataset (recommended first run)")
    print("2. Scrape news articles for fares")
    print("3. Enter fare manually")
    print("4. Skip -- data already collected")

    choice = input("\nOption: ").strip()

    if choice == "1":
        records = generate_seed_fares()
        with open(RAW_FARES_PATH, "w") as f:
            for rec in records:
                f.write(json.dumps(rec) + "\n")
        print(f"Generated {len(records)} seed fare records.")

    elif choice == "2":
        snippets = scrape_fare_news()
        if not snippets:
            print("No fare snippets found in news.")
        else:
            new_records = parse_snippets(snippets)
            with open(RAW_FARES_PATH, "a") as f:
                for rec in new_records:
                    f.write(json.dumps(rec) + "\n")
            print(f"Extracted {len(new_records)} fare records from news.")
            for i, s in enumerate(snippets[:5]):
                print(f"  [{i+1}] {s[:100]}")

    elif choice == "3":
        route = input("Route name: ").strip()
        try:
            price = int(input("Fare (Ksh): ").strip())
        except ValueError:
            print("Invalid price.")
            return
        ctx = input("Context (e.g. rainy, peak hour): ").strip()
        add_manual_fare(route, price, ctx)

    elif choice == "4":
        print("Skipping data collection.")

    else:
        print("Invalid option.")

    # show current data size
    if RAW_FARES_PATH.exists():
        with open(RAW_FARES_PATH) as f:
            count = sum(1 for _ in f)
        print(f"\nTotal fare records on file: {count}")


if __name__ == "__main__":
    main()
