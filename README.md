# MARG AAROHAN — AI-Assisted Road Safety

A road-memory prototype for Indian highways: the road records its hazards, so every
driver after you gets warned before the curve instead of after it.

## The problem
Indian highway hazards — potholes, blind curves, unmarked speed-breakers — are learned
by each driver for the first time, every time. No memory, no warning, no shared data.

## What this does (current state)
- A **rule-based hazard risk scorer** that takes road conditions (surface quality,
  visibility, curve severity, traffic density) and returns a 0-100 risk score.
- A **machine-learned classifier** (RandomForest) that predicts the risk band
  directly from 8 road-condition features.
- A 6,000-row synthetic dataset with a documented generator.
- A CLI demo, a prediction tool, and 10 unit tests.
- **Test accuracy: 85.25% · 5-fold CV: 84.78% ± 1.1%**

## Run it
```bash
python hazard_model.py
```

## Run the tests
```bash
python -m unittest discover -s tests -v
```

## Train the classifier
```bash
pip install -r requirements.txt
python data/generate_dataset.py --rows 6000
python model/train.py
python model/predict.py --demo
```

## Model results

| Metric | Value |
|---|---|
| Dataset | 6,000 rows · 8 features · 4 classes |
| Test accuracy | **85.25%** |
| 5-fold CV | **84.78% ± 1.10%** |
| Majority-class baseline | ~40% |

| Band | F1 | Recall |
|---|---|---|
| LOW | 0.92 | 0.91 |
| MODERATE | 0.84 | 0.83 |
| HIGH | 0.78 | 0.80 |
| CRITICAL | 0.67 | 0.71 |

Top features: `surface_quality` 0.26 · `visibility_m` 0.23 · `curve_severity` 0.19 ·
`has_warning_sign` 0.10 · `traffic_density` 0.09

**Honest limitation.** Labels come from a physics-informed risk function plus Gaussian
noise, not from logged road data. This validates the pipeline end to end; it is not a
real-world accuracy claim. `CRITICAL` is the weakest class because it is only 2.8% of
rows — and it is the class where a missed detection matters most. Fixing that recall
with real data is the highest-priority next step.

## Stack
Python 3.10+ · standard library only (zero install friction)

## Roadmap (next commits — do these in order)
- [x] Replace the rule-based scorer with a trained classifier (scikit-learn)
- [ ] Improve CRITICAL recall (class weighting, SMOTE, or focal loss)
- [ ] Replace synthetic data with logged road data
- [ ] Add GPS coordinates to the hazard model and a distance-based alert radius
- [ ] Build a small Flask API: `GET /hazards?lat=&lon=`
- [ ] Add a simple map view (Leaflet) showing recorded hazards
- [ ] Document the digital-twin architecture in `docs/architecture.md`

## Project status
Prototype. The scoring rules are real and tested; the ML layer is next.

## Author
Harsh Mishra — MCA, BIT Mesra · [LinkedIn](https://www.linkedin.com/in/harsh-mishra-150516307)
