# Freight Rate Predictions

## Project overview

This project predicts the posted freight rate in US dollars. Training uses 48,000 labeled loads from January through October 2025. The submission includes [12,000 November and December load predictions](validation_predictions.csv) and [31 daily predictions for a fixed December shipment](december_predictions.csv).

The full-schema model uses coordinates and a market index alongside the shared shipment inputs. The December chart uses a separate model because its input file omits the coordinates and market index.

## Results

These results use the same 28,890 chronological development records across three expanding-window folds. The unweighted and uncalibrated models are references on the same folds.

| Model | MAE | MAPE | Median absolute error | RMSE | R² |
| --- | ---: | ---: | ---: | ---: | ---: |
| Extended Huber, unweighted | $127.69 | 5.3844% | $50.08 | $637.08 | 0.82475 |
| Extended Huber, 30-day weighting, no correction | $111.62 | 4.7605% | $38.39 | $632.29 | 0.82738 |
| Extended Huber, 30-day weighting and proportional correction | **$102.01** | **4.4118%** | **$32.06** | **$628.25** | **0.82957** |
| December-compatible core Huber, 60-day weighting | $128.94 | 5.4316% | $48.99 | $634.90 | 0.82595 |

The core model had a **$54.38 MAE** on 4,196 Dry Van loads between 300 and 700 miles, inclusive. This subgroup is a development check for loads similar to the December example. [Generalization metrics](results/advanced_experiment_metrics.json) · [Distance experiment metrics](results/distance_experiment_metrics.json) · [Submission verification](results/submission_verification.json)

## Repository structure

```text
data/                    # Original CSVs to add locally
docs/                    # Methodology and reproduction guide
notebooks/               # Exploratory analysis and historical evaluations
results/                 # Model configuration, metrics, and verification records
scorer_results/          # Official scorer transcript and December chart
src/                     # Preprocessing, models, calibration, and prediction code
tests/                   # Unit and pipeline tests
requirements.txt         # Project dependency ranges
requirements-repro.txt   # Versions used for final verification
score.py                 # Supplied scorer
validation_predictions.csv
december_predictions.csv
```

## Environment setup

From the repository root, create and activate a virtual environment with Python 3.12. The final predictions were generated with Python 3.12.3 on Linux x86-64.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-repro.txt
python -m pip check
```

The final prediction run used NumPy 2.5.5, pandas 2.3.3, SciPy 1.18.1, scikit-learn 1.9.1, and CatBoost 1.2.10. The [reproduction guide](docs/reproducibility.md) lists the full environment and expected checksums.

## Dataset setup

Copy the following original assessment CSVs into `data/`. Use these exact paths even if the assessment instructions spell some filenames with underscores.

| Path | Role |
| --- | --- |
| `data/train-test.csv` | 48,000 labeled training rows |
| `data/validation.csv` | 12,000 unlabeled loads to predict |
| `data/validation-predictions-template.csv` | Submission identifiers and required row order |
| `data/december-chart-inputs.csv` | 31 rows with the fixed shipment inputs and December dates |

The original datasets, templates, and assessment instructions are excluded to avoid redistributing the supplied materials. The generated prediction CSVs and the supplied `score.py` are tracked.

## Reproduce the predictions

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m src.predict
```

The command loads and validates the training data, refits both models, and writes `validation_predictions.csv` and `december_predictions.csv` in the repository root. The full-schema correction uses distance-band medians calculated from earlier-only predictions. Imputation, encoding, and scaling are fitted separately on the training rows for each fit. The command also writes `results/prediction_summary.json`.

Final fitting took about 4.5 minutes per run in the verified environment. Runtime depends on hardware.

## Run the tests and scorer

```bash
python -m pytest -q
python score.py --predictions validation_predictions.csv --december-predictions december_predictions.csv
```

The current suite passed **131 tests**. The official scorer accepted both CSVs and generated [`scorer_results/candidate_december.png`](scorer_results/candidate_december.png). It checks the submission files and produces the chart. The actual November and December rates are unavailable to the supplied scorer. [Scorer transcript](scorer_results/score_output.txt)

## Model overview

- **Full schema.** Extended structured Huber regression predicts a dollar price with a 30-day recency half-life. A distance-band correction adds the shipment distance multiplied by the median residual per mile estimated from earlier predictions.
- **December schema.** Core structured Huber regression uses the six supplied fields and a 60-day recency half-life. Development results supported keeping the core model without a correction.

See the [technical methodology](docs/methodology.md) for feature groups, evaluation folds, calibration coefficients, and error analysis.

## Limitations

- The November and December validation rates are unavailable. The chronological folds were reused during model selection, leaving no untouched labeled test set.
- A small number of extreme-priced shipments accounts for a large share of dollar error. The two unseen-city checks showed different effects from calibration.
- Quote-time availability of `market_index` has not been independently established.
- The fixed December shipment varies only by date. The model produces one weekday rate and one weekend rate.
