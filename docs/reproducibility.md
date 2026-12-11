# Reproduce the submission

## 1. Set up the environment

Open a fresh checkout from the repository supplied with the assessment submission. Run every command below from the repository root. The verified environment was Python **3.12.3** on Linux x86-64. Use Python 3.12 with virtual environment support for these commands.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-repro.txt
python -m pip check
```

[`requirements-repro.txt`](../requirements-repro.txt) pins the numerical, modeling, plotting, test, and notebook packages used for verification. [`requirements.txt`](../requirements.txt) retains the normal installation requirements and version ranges. The reproducibility file pins the main packages and leaves their transitive dependencies to the installer.

| Package | Verified version | Package | Verified version |
| --- | --- | --- | --- |
| Python | 3.12.3 | NumPy | 2.5.5 |
| pandas | 2.3.3 | SciPy | 1.18.1 |
| scikit-learn | 1.9.1 | CatBoost | 1.2.10 |
| Matplotlib | 3.11.2 | Seaborn | 0.13.2 |
| pytest | 9.2.0 | ipykernel | 7.4.0 |

The local notebook environment also used IPython 9.19.1, `jupyter-client` 8.10.0, `jupyter-core` 5.9.1, and `matplotlib-inline` 0.2.2. Use a notebook-capable editor or frontend with the virtual environment as its kernel to run a notebook. The saved outputs can be read directly in the repository.

## 2. Add the original inputs

Place the assessment CSVs under these exact paths. If the package uses underscore filenames, use the hyphenated names below for the local copies. `score.py` is already present at the repository root.

| Path | Expected records |
| --- | ---: |
| `data/train-test.csv` | 48,000 |
| `data/validation.csv` | 12,000 |
| `data/validation-predictions-template.csv` | 12,000 |
| `data/december-chart-inputs.csv` | 31 |

The original CSVs and the local assessment instructions are excluded from tracking. Leave the template prediction columns blank. The prediction command writes separate output files in the repository root.

## 3. Run the pipeline

With the environment active and the inputs in place, run the tests, regenerate the predictions, and run the official scorer.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m pytest -q
python -m src.predict
python score.py --predictions validation_predictions.csv --december-predictions december_predictions.csv
sha256sum validation_predictions.csv december_predictions.csv scorer_results/candidate_december.png
```

The prediction command refits the two configurations recorded in [`results/final_model_selection.json`](../results/final_model_selection.json). It uses the 48,000 labeled January through October records, including four earlier-only calibration windows for the full-schema correction. Final fitting took about 4.5 minutes per run on the verification machine. Allow more time on slower hardware.

| Output | Expected content |
| --- | --- |
| `validation_predictions.csv` | 12,000 rows with `load_id,predicted_rate` in template order |
| `december_predictions.csv` | 31 rows with `pickup,delivery,distance,equipment,weight,date,predicted_rate` |
| `results/prediction_summary.json` | Fit timing, calibration details, prediction summaries, and CSV checksums |
| `scorer_results/candidate_december.png` | Official chart of the 31 daily December rates |

The scorer checks the submitted IDs, dates, fixed December inputs, and numeric rates. It generates the chart and reports acceptance of both files. It has no actual November or December prices for scoring predictive accuracy. The [saved transcript](../scorer_results/score_output.txt) and [verification record](../results/submission_verification.json) document the submitted run. The commands above do not regenerate those two audit files.

## 4. Compare checksums

| File | SHA-256 from the verified run |
| --- | --- |
| `validation_predictions.csv` | `aae1fb0d6e5a55668b71f9d0bf95c529582b661598f2f05b02399321209a885e` |
| `december_predictions.csv` | `86284a24ad04d1fa3445dd306d1d5a45cdc9296e41f7de8671ee405707cf61b1` |
| `scorer_results/candidate_december.png` | `af8d34b11e57cd0a8a6ade1170c33cf18c9457e7da76b9b01755fa552402591d` |

Two independent prediction runs with the recorded environment produced identical CSVs. Operating system, numerical libraries, and solver versions can affect floating-point results and cent rounding. Fonts and image dependencies can affect the PNG checksum even when the plotted values agree. The prediction summary also includes measured timings, which vary by run.

The documentation check reran all 131 tests in the project environment. A fresh Python 3.12.3 environment installed the pinned packages from a local wheel directory, imported the prediction pipeline, and passed 14 focused tests. The scorer accepted the existing submission CSVs there and produced a byte-identical chart. The full training and repeat-run prediction checksums come from the final submission verification run.

## Notebooks

Read the notebooks in numeric order. The stored outputs document each experiment stage. The first notebook reads the supplied CSVs. The later notebooks display the saved evaluation artifacts and can be read without retraining.

| Notebook | Purpose |
| --- | --- |
| [01 Exploratory data analysis](../notebooks/01_exploratory_data_analysis.ipynb) | Input checks, target distribution, and review of the supplied signals |
| [02 Pricing error analysis](../notebooks/02_pricing_error_analysis.ipynb) | Single-window baselines, structured regression, and error diagnostics |
| [03 Generalization analysis](../notebooks/03_generalization_analysis.ipynb) | Expanding-window evaluation, geographic checks, and recency experiments |
| [04 Distance optimization](../notebooks/04_distance_optimization.ipynb) | Distance-aware experiments and selection of the proportional residual correction |
