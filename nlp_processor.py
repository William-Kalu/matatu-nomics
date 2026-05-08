import pandas as pd
import re
import json
import os

def load_route_patterns():
    """Load route names/numbers for fuzzy matching."""
    if not os.path.exists("data/route_mapping.csv"):
        return None
        
    df = pd.read_csv("data/route_mapping.csv")
    keywords = set()
    for name in df['route_long_name'].dropna():
        # Extract keywords from route descriptions
        parts = re.split(r'[-/]', name)
        for p in parts:
            p = p.strip().lower()
            if len(p) > 3:
                keywords.add(p)
                
    for num in df['route_short_name'].astype(str):
        keywords.add(num.lower())
        
    return list(keywords)

def extract_info(text, route_keywords):
    """Extract Route and Price from a text snippet."""
    # Find price (Ksh 150, 150ksh, 150/-)
    price_pattern = r'(?:ksh|sh)?\s?(\d{2,3})(?:\s?ksh|/-)?'
    price_match = re.search(price_pattern, text.lower())
    price = int(price_match.group(1)) if price_match else None
    
    # Find route
    found_route = None
    for kw in route_keywords:
        if kw in text.lower():
            found_route = kw
            break
            
    return found_route, price

def process_raw_data():
    keywords = load_route_patterns()
    if not keywords: return

    print("Processing raw fares...")
    clean_data = []
    
    if os.path.exists("data/raw_fares.jsonl"):
        with open("data/raw_fares.jsonl", "r") as f:
            for line in f:
                item = json.loads(line)
                route = item.get("route")
                price = item.get("price")
                
                # If fields are missing, try extracting from context
                if not route or not price:
                    context = item.get("context", "")
                    e_route, e_price = extract_info(context, keywords)
                    route = route or e_route
                    price = price or e_price
                
                if route and price:
                    clean_data.append({
                        "route": route,
                        "price": price,
                        "date": item.get("date"),
                        "context": item.get("context", ""),
                        "condition": "Unknown" 
                    })
    
    df_clean = pd.DataFrame(clean_data)
    df_clean.to_csv("data/cleaned_fares.csv", index=False)
    print(f"Success! Processed {len(df_clean)} records to data/cleaned_fares.csv")

if __name__ == "__main__":
    process_raw_data()
