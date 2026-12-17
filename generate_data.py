"""Creates sample property datasets (one CSV per city + a combined file).
The data is synthetic but follows realistic pricing rules. Replace with real data any time:
just keep the same column names."""
import os
import numpy as np
import pandas as pd

rng = np.random.default_rng(42)

CITIES = {
    "Kolkata": {"base": 6500, "localities": {
        "Salt Lake": 1.25, "New Town": 1.2, "Ballygunge": 1.6, "Behala": 0.85,
        "Dum Dum": 0.8, "Garia": 0.8, "Tollygunge": 1.0}},
    "Mumbai": {"base": 24000, "localities": {
        "Bandra": 2.2, "Andheri": 1.3, "Powai": 1.5, "Thane": 0.8,
        "Navi Mumbai": 0.75, "Borivali": 0.95, "Worli": 2.6}},
    "Bengaluru": {"base": 9500, "localities": {
        "Whitefield": 1.1, "Koramangala": 1.5, "Indiranagar": 1.6, "Electronic City": 0.8,
        "HSR Layout": 1.3, "Yelahanka": 0.85, "Jayanagar": 1.35}},
}
FURNISHING = {"Unfurnished": 0.97, "Semi-Furnished": 1.0, "Furnished": 1.08}
TYPES = {"Apartment": 1.0, "Independent House": 1.08, "Villa": 1.25}


def make_city(city, cfg, n=1500):
    locs = list(cfg["localities"])
    d = pd.DataFrame({"city": [city] * n})
    d["locality"] = rng.choice(locs, n)
    d["property_type"] = rng.choice(list(TYPES), n, p=[0.75, 0.15, 0.10])
    d["area_sqft"] = np.clip(rng.normal(1000, 350, n), 350, 3000).round(-1).astype(int)
    d["bedrooms"] = np.clip(np.round(d.area_sqft / 450 + rng.normal(0, 0.4, n)), 1, 5).astype(int)
    d["bathrooms"] = np.clip(d.bedrooms - rng.integers(0, 2, n), 1, 5).astype(int)
    d["age_years"] = rng.integers(0, 31, n)
    d["floor"] = rng.integers(0, 25, n)
    d["distance_km"] = rng.uniform(1, 25, n).round(1)
    d["parking"] = rng.integers(0, 2, n)
    d["lift"] = ((d.floor > 3) | (rng.random(n) < 0.3)).astype(int)
    d["furnishing"] = rng.choice(list(FURNISHING), n, p=[0.35, 0.40, 0.25])

    ppsf = (cfg["base"] * d.locality.map(cfg["localities"])
            * (1 - 0.008 * d.age_years) * (1 - 0.012 * d.distance_km)
            * (1 + 0.05 * d.parking) * (1 + 0.04 * d.lift)
            * d.furnishing.map(FURNISHING) * d.property_type.map(TYPES)
            * (1 + 0.004 * d.floor.clip(upper=15)) * rng.normal(1, 0.06, n))
    d["price_per_sqft"] = ppsf.round(0).astype(int)
    d["price_lakh"] = (d.area_sqft * ppsf / 100000).round(2)   # price in INR lakh
    return d


if __name__ == "__main__":
    os.makedirs("data", exist_ok=True)
    frames = []
    for city, cfg in CITIES.items():
        df = make_city(city, cfg)
        df.to_csv(f"data/{city.lower()}_properties.csv", index=False)
        frames.append(df)
    pd.concat(frames, ignore_index=True).to_csv("data/all_properties.csv", index=False)
    print("Datasets created in /data")
