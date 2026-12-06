"""
Predict a risk band for a single road condition using the trained model.

Examples:
    python model/predict.py --surface 3 --visibility 120 --curve 2 --traffic 6 \
        --warning 0 --speed 80 --rain 30 --night 1

    python model/predict.py --demo
"""

import argparse
import os

import joblib
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(HERE, "marg_classifier.joblib")

DEMOS = [
    ("NH-33 monsoon pothole stretch",  [3, 120, 2, 6, 0, 80, 30, 1]),
    ("Blind hairpin, Ranchi ring road", [8, 40, 9, 4, 0, 60, 0, 0]),
    ("Fresh asphalt, light traffic",    [10, 300, 0, 2, 0, 100, 0, 0]),
    ("Unmarked speed-breaker, village", [4, 80, 1, 5, 1, 50, 10, 0]),
]


def load():
    if not os.path.exists(MODEL_PATH):
        raise SystemExit("Model not found. Run: python model/train.py")
    return joblib.load(MODEL_PATH)


def predict(bundle, values):
    model = bundle["model"]
    features = bundle["features"]
    row = pd.DataFrame([values], columns=features)
    proba = model.predict_proba(row)[0]
    label = model.predict(row)[0]
    ranked = sorted(zip(model.classes_, proba), key=lambda t: t[1], reverse=True)
    return label, ranked


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--surface", type=int)
    parser.add_argument("--visibility", type=int)
    parser.add_argument("--curve", type=int)
    parser.add_argument("--traffic", type=int)
    parser.add_argument("--warning", type=int, default=0)
    parser.add_argument("--speed", type=int, default=60)
    parser.add_argument("--rain", type=int, default=0)
    parser.add_argument("--night", type=int, default=0)
    parser.add_argument("--demo", action="store_true")
    args = parser.parse_args()

    bundle = load()

    if args.demo:
        for name, values in DEMOS:
            label, ranked = predict(bundle, values)
            top = ", ".join(f"{k} {v*100:.0f}%" for k, v in ranked[:2])
            print(f"{name}\n  -> {label}   ({top})\n")
        return

    if args.surface is None:
        parser.error("provide --demo, or all of --surface --visibility --curve --traffic")

    values = [
        args.surface, args.visibility, args.curve, args.traffic,
        args.warning, args.speed, args.rain, args.night,
    ]
    label, ranked = predict(bundle, values)
    print(f"risk band: {label}")
    for cls, p in ranked:
        print(f"  {cls:9s} {p*100:5.1f}%")


if __name__ == "__main__":
    main()
