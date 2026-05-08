import requests
from bs4 import BeautifulSoup
import json
import os
from datetime import datetime

def search_news_fares():
    """
    Search news articles for fare mentions.
    Useful for catching general price hikes across multiple routes.
    """
    print("Searching news for fare reports...")
    search_url = "https://www.google.com/search?q=Nairobi+matatu+fares+increase+2026+list"
    headers = {'User-Agent': 'Mozilla/5.0'}
    
    try:
        r = requests.get(search_url, headers=headers)
        r.raise_for_status()
        soup = BeautifulSoup(r.text, 'html.parser')
        
        snippets = []
        for g in soup.find_all('div', class_='BNeawe s3v9rd AP7Wnd'):
            text = g.get_text()
            if "Ksh" in text or "fare" in text.lower():
                snippets.append(text)
        
        return snippets
    except Exception as e:
        print(f"Search failed: {e}")
        return []

def add_manual_fare(route, price, context="Manual"):
    """Manually add a fare data point."""
    data_point = {
        "route": route,
        "price": price,
        "date": datetime.now().strftime("%Y-%m-%d"),
        "source": "Manual Entry",
        "context": context
    }
    
    with open("data/raw_fares.jsonl", "a") as f:
        f.write(json.dumps(data_point) + "\n")
    print(f"Added: {route} - Ksh {price}")

if __name__ == "__main__":
    if not os.path.exists("data"):
        os.makedirs("data")
        
    print("--- Matatu Fare Collector ---")
    print("1. Search news snippets")
    print("2. Enter fare manually")
    
    choice = input("Option: ")
    
    if choice == "1":
        results = search_news_fares()
        if not results:
            print("No new snippets found.")
        else:
            for i, snippet in enumerate(results[:5]):
                print(f"\n[{i+1}] {snippet}")
    elif choice == "2":
        r = input("Route: ")
        try:
            p = int(input("Price (Ksh): "))
            c = input("Context (e.g. Rainy): ")
            add_manual_fare(r, p, c)
        except ValueError:
            print("Invalid price format.")
