"""Generate a realistic synthetic Indian Railways (IRCTC) train delay dataset."""

from pathlib import Path
import numpy as np
import pandas as pd


ROUTES = [
    ("Mumbai-Delhi", 1384, 14),
    ("Mumbai-Pune", 192, 6),
    ("Delhi-Howrah", 1447, 16),
    ("Chennai-Bengaluru", 362, 8),
    ("Pune-Nagpur", 888, 12),
    ("Mumbai-Ahmedabad", 491, 9),
    ("Delhi-Lucknow", 511, 10),
    ("Hyderabad-Visakhapatnam", 701, 11),
]

TRAIN_TYPES = {
    "Rajdhani": -8.0,
    "Shatabdi": -6.0,
    "Superfast": 4.0,
    "Express": 14.0,
    "Passenger": 24.0,
}

WEATHER_DELAY = {
    "Clear": 0.0,
    "Light Rain": 9.0,
    "Heavy Rain": 26.0,
    "Fog": 38.0,
    "Dense Fog": 68.0,
}

SEASON_MULTIPLIER = {
    "Summer": 1.00,
    "Monsoon": 1.28,
    "Winter": 1.35,
    "Post-Monsoon": 1.05,
}


def generate_dataset(n_samples: int = 2500, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    records = []

    train_type_names = list(TRAIN_TYPES.keys())
    train_type_probs = [0.12, 0.10, 0.30, 0.33, 0.15]
    seasons = list(SEASON_MULTIPLIER.keys())

    for idx in range(n_samples):
        route_name, base_distance, base_stops = ROUTES[rng.integers(0, len(ROUTES))]
        train_type = rng.choice(train_type_names, p=train_type_probs)
        season = rng.choice(seasons)

        if season == "Winter":
            weather = rng.choice(
                ["Clear", "Fog", "Dense Fog"], p=[0.42, 0.35, 0.23]
            )
        elif season == "Monsoon":
            weather = rng.choice(
                ["Clear", "Light Rain", "Heavy Rain"], p=[0.30, 0.42, 0.28]
            )
        else:
            weather = rng.choice(["Clear", "Light Rain"], p=[0.85, 0.15])

        day_of_week = int(rng.integers(0, 7))
        is_weekend = int(day_of_week >= 5)
        departure_hour = int(rng.integers(0, 24))
        is_peak_hour = int(departure_hour in {7, 8, 9, 17, 18, 19, 20, 21})

        distance_km = int(base_distance + rng.integers(-25, 26))
        num_stops = max(2, int(base_stops + rng.integers(-2, 4)))
        route_congestion = round(float(rng.uniform(0.20, 0.98)), 2)
        departure_delay_min = max(0.0, round(float(rng.exponential(scale=10.5)), 1))

        # Physics-inspired nonlinear delay model with realistic Indian Railways balance
        weather_congestion_penalty = WEATHER_DELAY[weather] * (0.45 + 0.85 * route_congestion)
        expected_delay = (
            -10.0
            + 0.72 * departure_delay_min
            + 0.008 * distance_km
            + 0.55 * num_stops
            + 16.0 * (route_congestion ** 1.6)
            + TRAIN_TYPES[train_type] * 0.65
            + weather_congestion_penalty * 0.60
            + 5.5 * is_peak_hour
            + 3.0 * is_weekend
        ) * SEASON_MULTIPLIER[season]

        noise = rng.normal(0.0, 6.5)
        arrival_delay_min = max(0.0, round(float(expected_delay + noise), 1))

        if arrival_delay_min <= 15:
            delay_category = "On-Time"
        elif arrival_delay_min <= 45:
            delay_category = "Minor Delay"
        else:
            delay_category = "Major Delay"

        records.append(
            {
                "trip_id": f"IRCTC-{10000 + idx}",
                "route": route_name,
                "train_type": train_type,
                "season": season,
                "weather": weather,
                "day_of_week": day_of_week,
                "is_weekend": is_weekend,
                "departure_hour": departure_hour,
                "is_peak_hour": is_peak_hour,
                "distance_km": distance_km,
                "num_stops": num_stops,
                "route_congestion": route_congestion,
                "departure_delay_min": departure_delay_min,
                "arrival_delay_min": arrival_delay_min,
                "delay_category": delay_category,
            }
        )

    return pd.DataFrame(records)


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    data_dir = root / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    df = generate_dataset()
    out_path = data_dir / "irctc_train_delays.csv"
    df.to_csv(out_path, index=False)
    print(f"Generated {len(df)} records -> {out_path}")
    print(df["delay_category"].value_counts().to_string())


if __name__ == "__main__":
    main()
