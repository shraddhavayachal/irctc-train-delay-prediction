"""CLI inference script for predicting IRCTC train arrival delays."""

import argparse
from pathlib import Path
import joblib
import pandas as pd


def categorize_delay(minutes: float) -> str:
    if minutes <= 15:
        return "On-Time"
    if minutes <= 45:
        return "Minor Delay"
    return "Major Delay"


def predict_delay(sample: dict) -> tuple[float, str]:
    root = Path(__file__).resolve().parents[1]
    model_path = root / "models" / "delay_predictor.joblib"
    if not model_path.exists():
        raise FileNotFoundError(
            "Model not found. Run `python src/train_model.py` first."
        )
    pipeline = joblib.load(model_path)
    df = pd.DataFrame([sample])
    minutes = max(0.0, float(pipeline.predict(df)[0]))
    return round(minutes, 1), categorize_delay(minutes)


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict IRCTC train arrival delay.")
    parser.add_argument("--route", default="Mumbai-Delhi")
    parser.add_argument("--train-type", default="Superfast")
    parser.add_argument("--season", default="Winter")
    parser.add_argument("--weather", default="Fog")
    parser.add_argument("--day-of-week", type=int, default=5)
    parser.add_argument("--departure-hour", type=int, default=19)
    parser.add_argument("--distance-km", type=int, default=1384)
    parser.add_argument("--num-stops", type=int, default=14)
    parser.add_argument("--congestion", type=float, default=0.72)
    parser.add_argument("--departure-delay", type=float, default=18.0)
    args = parser.parse_args()

    sample = {
        "route": args.route,
        "train_type": args.train_type,
        "season": args.season,
        "weather": args.weather,
        "day_of_week": args.day_of_week,
        "is_weekend": int(args.day_of_week >= 5),
        "departure_hour": args.departure_hour,
        "is_peak_hour": int(args.departure_hour in {7, 8, 9, 17, 18, 19, 20, 21}),
        "distance_km": args.distance_km,
        "num_stops": args.num_stops,
        "route_congestion": args.congestion,
        "departure_delay_min": args.departure_delay,
    }

    delay_min, status = predict_delay(sample)
    print(f"Route: {args.route} ({args.train_type}, {args.weather} / {args.season})")
    print(f"Predicted Arrival Delay: {delay_min:.1f} minutes  ->  Status: {status}")


if __name__ == "__main__":
    main()
