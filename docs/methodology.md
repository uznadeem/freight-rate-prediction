# Technical methodology

## Data and quality

| Input | Rows | Date range | Role |
| --- | ---: | --- | --- |
| Labeled training loads | 48,000 | January 1 to October 31, 2025 | Model fitting and development evaluation |
| Validation loads | 12,000 | November 1 to December 31, 2025 | Unlabeled submission inputs |
| Fixed December shipment | 31 | December 1 to 31, 2025 | Daily chart inputs |

The training and validation files contain shipment identifiers, pickup and delivery cities, four endpoint coordinates, road distance in miles, equipment, weight in pounds, date, `market_index`, and `quote_signal`. Only training has `posted_rate`, the target in US dollars. The December file supplies pickup, delivery, distance, equipment, weight, and date, plus a blank `predicted_rate` column. Only the date varies in that file.

| Quality check | Training | Validation |
| --- | ---: | ---: |
| Missing weight | 300 | 165 |
| Negative weight | 292 | 145 |
| Missing market index | 374 | 249 |
| Duplicate rows or duplicate load IDs | 0 | 0 |
| Invalid dates, out-of-range coordinates, or nonpositive distance | 0 | 0 |

No weights were zero. Positive weights of 47,500 lb appeared 1,191 times in training. The source gives no basis for treating this value as invalid. All training rates were positive. They ranged from $57.22 to $25,533.00, with a median of $2,030.76 and a 99th percentile of $5,972.83. Of the 48,000 rates, 103 exceeded $10,000. These unusual prices were retained because size alone does not establish a data error. [Exploratory data analysis](../notebooks/01_exploratory_data_analysis.ipynb)

## Preprocessing and features

The [preprocessor](../src/preprocessing.py) learns the median positive weight and, when available, the median finite market index from each training subset. It replaces missing, nonfinite, and nonpositive weights and fills missing or nonfinite market index values. It parses dates as `YYYY-MM-DD` and rejects invalid or missing dates. It copies the input and preserves row order. The model fits its city encoder and sparse scaler on the same training subset. Unseen city categories produce zero indicators for that endpoint.

The final [structured feature design](../src/pricing_models.py) uses mileage, squared mileage, square-root mileage, weight, and mileage-by-weight terms. It adds equipment indicators with mileage and weight interactions, separate one-hot pickup and delivery indicators multiplied by mileage, and a weekend flag with a mileage interaction. The extended schema adds the four coordinates, the market index, and interactions among those fields, mileage, weight, and equipment. The core model uses the shared shipment fields. Earlier tabular models used a separate [feature builder](../src/features.py) with directional routes and additional calendar fields.

`load_id` is used to align predictions with the submission template. It has no role in fitting. The final models exclude `quote_signal` because it closely matched realized rate per mile for about 96% of loads in several months and had a strong negative rank association in others. Its source and timing are unknown. Those observations raised a leakage concern without establishing how the signal was produced. The availability of `market_index` at quote time also remains unverified.

## Evaluation strategy

Chronological folds keep later loads out of the earlier fits and expose the models to changes in the market over time. Each fold fits its own preprocessing and weights.

| 2025 training period | Training rows | Evaluation period | Evaluation rows |
| --- | ---: | --- | ---: |
| January through April | 19,110 | May and June | 9,696 |
| January through June | 28,806 | July and August | 9,671 |
| January through August | 38,477 | September and October | 9,523 |

These 28,890 evaluation rows became development evidence through repeated model selection. There is no untouched independent labeled test set remaining. MAE is the mean absolute error in dollars. MAPE is the mean absolute percentage error relative to the actual posted rate.

Two unseen-city checks used seeds `42` and `1729`. Each removed January through June training rows involving any of four selected cities at either endpoint. Each evaluated July and August loads that touched the corresponding held-out cities. The checks used 24,499 training and 1,465 evaluation loads for seed `42`, and 25,145 and 1,204 for seed `1729`. They test a controlled loss of geographic coverage on overlapping calendar periods. Each result applies to its own held-out cities. [Fold and city metrics](../results/distance_experiment_metrics.json)

## Model development and selection

The first experiments used the training median rate per mile multiplied by distance and a one-hot linear regression. Random forest, histogram gradient boosting, and CatBoost followed. The figures below are from the same 9,671 July and August loads, with training through June.

| Early model | MAE | MAPE |
| --- | ---: | ---: |
| Median rate per mile | $249.01 | 11.16% |
| Linear regression | $261.75 | 16.68% |
| Extended random forest | $288.72 | 11.75% |
| Extended histogram gradient boosting | $144.93 | 6.51% |
| Extended CatBoost | $140.34 | 6.29% |
| Scaled extended structured Huber | $103.88 | 4.46% |

Sources for this single-window comparison are the [baseline metrics](../results/baseline_metrics.json), [model comparison](../results/model_comparison_metrics.json), and [structured-pricing experiments](../results/pricing_experiment_metrics.json). The Huber design represented the observed dependence on distance directly and reduced the influence of extreme residuals during fitting. It used a sparse design with one model per input schema.

On the three expanding-window folds, adding 30-day recency weighting lowered extended Huber MAE from $127.69 to $111.62. Distance-specialized fits, distance-weighted fitting, and alternative targets failed to improve on the recency-weighted reference. For example, the two distance specialists had $111.72 MAE. The proportional residual correction reduced MAE to $102.01 within the same protocol. Applying that correction to the 60-day core model raised MAE from $128.94 to $145.85, which supported retaining the uncorrected core model for December. [Recency comparison](../results/advanced_experiment_metrics.json) · [Distance experiments](../results/distance_experiment_metrics.json)

## Recency weighting

For a training load dated `date_i`, the code computes `age_days = latest_training_date - date_i` in days. Its weight is `0.5 ** (age_days / half_life_days)`. The weights are then divided by their mean within that training subset. The latest training date is recomputed for every fit, including each earlier calibration fit. The selected half-lives are 30 days for the extended model and 60 days for the core model. Older loads receive less weight, so recent observations have more influence when rates shift.

## Distance-aware residual calibration

For each labeled load scored by a model fitted on earlier dates, the residual is `(posted_rate - base_predicted_rate) / distance`. The correction uses the median in the load's distance band.

```text
corrected_rate = base_predicted_rate + distance * median_residual_per_mile_for_band
```

Using earlier-only predictions measures forecast bias on rows the base model did not fit. During development, the correction learns only from residuals inside that fold's training period. The final fit can also use September and October residuals because those dates are part of its labeled training history.

| Earlier training period | Prediction period | Historical training rows | Residuals |
| --- | --- | ---: | ---: |
| January and February | March and April | 9,255 | 9,855 |
| January through April | May and June | 19,110 | 9,696 |
| January through June | July and August | 28,806 | 9,671 |
| January through August | September and October | 38,477 | 9,523 |
| | Total | | **38,745** |

| Distance band | Residuals | Fitted USD per mile |
| --- | ---: | ---: |
| Up to 300 miles | 3,225 | +0.04508860 |
| Over 300 through 700 miles | 9,995 | +0.03724379 |
| Over 700 through 1,500 miles | 14,506 | +0.03360016 |
| Over 1,500 miles | 11,019 | +0.03235967 |

A band needs 30 residuals. Smaller or empty bands use the global median residual per mile. The production global median was +$0.03472137 per mile. All four bands reached the minimum. [Calibration code](../src/calibration.py) · [Production calibration record](../results/submission_verification.json)

## Error analysis

| Distance band | Development loads | Final extended MAE | Final extended MAPE |
| --- | ---: | ---: | ---: |
| Up to 300 miles | 2,412 | $25.03 | 4.5239% |
| Over 300 through 700 miles | 7,476 | $50.20 | 4.6925% |
| Over 700 through 1,500 miles | 10,796 | $96.79 | 4.1536% |
| Over 1,500 miles | 8,206 | $178.69 | 4.4628% |

Longer shipments generally cost more, so errors of similar percentage size can represent larger dollar misses. The correction moved average signed error, defined as predicted minus actual, from −$73.89 to −$38.36 and median signed error from −$27.79 to −$2.51. The 289 largest absolute misses accounted for 50.17% of total dollar error. Loads within the training-derived first and 99th percentile rate-per-mile bounds had $48.25 MAE and 2.04% MAPE. The low rate-per-mile tail had greater percentage error than the high tail because its actual prices were smaller, while the high tail had higher dollar MAE.

On the unseen-city checks, calibration moved MAE from $136.38 to $133.52 for seed `42` and from $85.37 to $91.75 for seed `1729`. The pooled chronological improvement came with a geographic tradeoff. [Distance and stress-test results](../results/distance_experiment_metrics.json)

## Final training and prediction

The [prediction pipeline](../src/predict.py) refits both approved models on all 48,000 labeled rows from January 1 through October 31, 2025. The full-schema fit also uses the four earlier-only calibration windows above. Both models predict `posted_rate` directly. The implementation fits the target in thousands of dollars and converts the predictions back to dollars. The final settings use `epsilon=1.35`, `alpha=0.1`, `tol=1e-6`, and `max_iter=6000`. [Final model selection](../results/final_model_selection.json)

The pipeline writes the validation predictions in template order and preserves the fixed December inputs. It checks for finite, positive rates and writes cents. No floor adjustments were needed in the verified run. Two independent runs in the same environment produced byte-identical CSVs. The supplied scorer accepted both files and generated the [December chart](../scorer_results/candidate_december.png). Its checks cover submission structure and chart inputs. The chronological development results are the available accuracy evidence because the final validation loads are unlabeled. [Submission verification](../results/submission_verification.json)
