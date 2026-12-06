# MARG AAROHAN — AI-Assisted Road Safety

A road-memory prototype for Indian highways: the road records its hazards, so every
driver after you gets warned before the curve instead of after it.

## The problem
Indian highway hazards — potholes, blind curves, unmarked speed-breakers — are learned
by each driver for the first time, every time. No memory, no warning, no shared data.

## What this does (current state)
- A **hazard risk scorer** that takes road conditions (surface quality, visibility,
  curve severity, traffic density) and returns a 0-100 risk score with a severity band.
- A sample hazard dataset for 10 Indian highway scenarios.
- A CLI demo you can run in one command.
- Unit tests covering the scoring rules.

## Run it
```bash
python hazard_model.py
```

## Run the tests
```bash
python -m unittest discover -s tests -v
```

## Stack
Python 3.10+ · standard library only (zero install friction)

## Roadmap (next commits — do these in order)
- [ ] Replace the rule-based scorer with a trained classifier (scikit-learn)
- [ ] Add GPS coordinates to the hazard model and a distance-based alert radius
- [ ] Build a small Flask API: `GET /hazards?lat=&lon=`
- [ ] Add a simple map view (Leaflet) showing recorded hazards
- [ ] Document the digital-twin architecture in `docs/architecture.md`

## Project status
Prototype. The scoring rules are real and tested; the ML layer is next.

## Author
Harsh Mishra — MCA, BIT Mesra · [LinkedIn](https://www.linkedin.com/in/harsh-mishra-150516307)
