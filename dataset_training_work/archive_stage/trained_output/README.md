# Trained Model Output

This output was produced from `core_reference/historical_transitions.csv`.

## Task

Binary classification: predict `ignited_next_step` from:

- `scenario_id`
- `fuel_density`
- `moisture`
- `slope_deg`
- `wind_toward_target_ms`
- `distance_m`

The archive did not specify a required model or target. This is the clearest
supervised-learning table in the supplied data, so it was used as the training
target.

## Files

- `best_model.joblib`: selected scikit-learn pipeline
- `metrics.json`: dataset, split, model-comparison, and metric details
- `test_predictions.csv`: holdout predictions

## Method

The 12,120 rows were split randomly into 80% train / 20% test with stratification
and `random_state=42`. Median imputation was used for missing `moisture`
values. Logistic regression, random forest, and histogram gradient boosting
were compared using ROC AUC. Logistic regression was selected.

## Evaluation

- Selected model: logistic regression
- ROC AUC: 0.8358
- Accuracy: 0.7500
- Balanced accuracy: 0.7542

These results are holdout estimates from a random split, not necessarily
out-of-scenario generalization. Scenario identifiers should be treated carefully
because the random split may place rows from the same scenario in train and test.
