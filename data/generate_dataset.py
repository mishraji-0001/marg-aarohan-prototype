"""
Generate a synthetic road-hazard dataset for MARG AAROHAN.

IMPORTANT — honesty note:
    These labels come from a physics-informed risk function plus noise, not from
    field data. Training on them validates the ML *pipeline*, not real-world
    accuracy. Replace this generator with logged road data when available.

Run:
    python data/generate_dataset.py --rows 6000
"""

import argparse
import csv
import math
import os
import random

FEATURES = [
    "surface_quality",   # 0 broken .. 10 fresh asphalt
    "visibility_m",      # metres of clear forward visibility
    "curve_severity",    # 0 straight .. 10 blind hairpin
    "traffic_density",   # 0 empty .. 10 bumper to bumper
    "has_warning_sign",  # 0 / 1
    "speed_limit_kmph",  # 30 .. 100
    "rainfall_mm",       # 0 .. 50
    "is_night",          # 0 / 1
]
LABEL = "risk_band"
SCORE = "risk_score"
BANDS = ["LOW", "MODERATE", "HIGH", "CRITICAL"]


def band(score: float) -> str:
    if score >= 75:
        return "CRITICAL"
    if score >= 55:
        return "HIGH"
    if score >= 35:
        return "MODERATE"
    return "LOW"


def true_risk(surface, visibility, curve, traffic, warning, speed, rain, night) -> float:
    """Physics-informed latent risk, 0-100, before noise."""
    s = surface / 10.0
    v = 1.0 - min(visibility, 350) / 350.0
    c = curve / 10.0
    t = traffic / 10.0
    sp = (speed - 30) / 70.0
    r = rain / 50.0

    base = (
        0.26 * (1 - s)
        + 0.20 * v
        + 0.20 * c
        + 0.10 * t
        + 0.08 * sp
    )
    # interactions: a blind curve at night in rain is worse than the sum of parts
    base += 0.10 * c * v
    base += 0.06 * r * (1 - s)
    base += 0.05 * t * (1 - s)
    base += 0.04 * night * c

    if warning:
        base -= 0.12

    return max(0.0, min(1.0, base)) * 100.0


def generate(rows: int, seed: int, out_path: str) -> dict:
    rng = random.Random(seed)
    data = []
    for _ in range(rows):
        rec = {
            "surface_quality": rng.randint(0, 10),
            "visibility_m": rng.randint(10, 400),
            "curve_severity": rng.randint(0, 10),
            "traffic_density": rng.randint(0, 10),
            "has_warning_sign": rng.randint(0, 1),
            "speed_limit_kmph": rng.choice([30, 40, 50, 60, 70, 80, 90, 100]),
            "rainfall_mm": rng.randint(0, 50),
            "is_night": rng.randint(0, 1),
        }
        clean = true_risk(
            rec["surface_quality"], rec["visibility_m"], rec["curve_severity"],
            rec["traffic_density"], rec["has_warning_sign"], rec["speed_limit_kmph"],
            rec["rainfall_mm"], rec["is_night"],
        )
        # measurement noise: real sensors are not perfect
        noisy = max(0.0, min(100.0, clean + rng.gauss(0, 3.5)))
        rec[SCORE] = round(noisy, 1)
        rec[LABEL] = band(noisy)
        data.append(rec)

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FEATURES + [SCORE, LABEL])
        writer.writeheader()
        writer.writerows(data)

    counts = {}
    for rec in data:
        counts[rec[LABEL]] = counts.get(rec[LABEL], 0) + 1
    return {"rows": len(data), "bands": counts, "path": out_path}


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=int, default=6000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", default=os.path.join(here, "hazards.csv"))
    args = parser.parse_args()

    summary = generate(args.rows, args.seed, args.out)
    print("rows:", summary["rows"])
    for b in BANDS:
        n = summary["bands"].get(b, 0)
        pct = 100.0 * n / summary["rows"]
        print(f"  {b:9s} {n:5d}  ({pct:5.1f}%)")
    print("written:", summary["path"])
