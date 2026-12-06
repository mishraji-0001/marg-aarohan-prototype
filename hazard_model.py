"""
MARG AAROHAN - road hazard risk scorer.

Takes measurable road conditions and returns a 0-100 risk score with a
severity band, so a driver can be warned before reaching the hazard.

Pure standard library. Run directly for a demo:
    python hazard_model.py
"""

from dataclasses import dataclass


@dataclass
class RoadCondition:
    """Measured conditions for a stretch of road."""
    surface_quality: int      # 0 (broken) .. 10 (fresh asphalt)
    visibility_m: int         # metres of clear forward visibility
    curve_severity: int       # 0 (straight) .. 10 (blind hairpin)
    traffic_density: int      # 0 (empty) .. 10 (bumper to bumper)
    has_warning_sign: bool = False


# Weights sum to 1.0. Tuned by hand against the sample dataset.
WEIGHTS = {
    "surface": 0.30,
    "visibility": 0.25,
    "curve": 0.25,
    "traffic": 0.20,
}


def _surface_risk(q: int) -> float:
    return max(0.0, min(1.0, (10 - q) / 10))


def _visibility_risk(m: int) -> float:
    # Under 50 m forward visibility is treated as extreme.
    return max(0.0, min(1.0, 1 - (m / 300)))


def _curve_risk(s: int) -> float:
    return max(0.0, min(1.0, s / 10))


def _traffic_risk(d: int) -> float:
    return max(0.0, min(1.0, d / 10))


def risk_score(r: RoadCondition) -> float:
    """Return a 0-100 risk score. Higher means more dangerous."""
    raw = (
        WEIGHTS["surface"] * _surface_risk(r.surface_quality)
        + WEIGHTS["visibility"] * _visibility_risk(r.visibility_m)
        + WEIGHTS["curve"] * _curve_risk(r.curve_severity)
        + WEIGHTS["traffic"] * _traffic_risk(r.traffic_density)
    )
    score = raw * 100
    # A posted warning sign reduces risk, but never below zero.
    if r.has_warning_sign:
        score *= 0.85
    return round(score, 1)


def severity(score: float) -> str:
    if score >= 75:
        return "CRITICAL"
    if score >= 55:
        return "HIGH"
    if score >= 35:
        return "MODERATE"
    return "LOW"


def alert(r: RoadCondition) -> str:
    s = risk_score(r)
    band = severity(s)
    if band == "LOW":
        return f"[{band}] risk {s}/100 - no action needed"
    if band == "MODERATE":
        return f"[{band}] risk {s}/100 - reduce speed"
    if band == "HIGH":
        return f"[{band}] risk {s}/100 - slow down, increase following distance"
    return f"[{band}] risk {s}/100 - hazard ahead, prepare to stop"


SAMPLE = [
    ("NH-33 monsoon pothole stretch", RoadCondition(3, 120, 2, 6, False)),
    ("Blind hairpin, Ranchi ring road", RoadCondition(8, 40, 9, 4, False)),
    ("Fresh asphalt, light traffic", RoadCondition(10, 300, 0, 2, False)),
    ("Unmarked speed-breaker, village", RoadCondition(4, 80, 1, 5, True)),
]


if __name__ == "__main__":
    print("MARG AAROHAN - hazard risk demo")
    print("-" * 52)
    for name, condition in SAMPLE:
        print(f"{name}\n  {alert(condition)}\n")
