# Uncertainty analysis command

This command evaluates uncertainty in the existing test predictions. It does not download data, load model pickles, fit models, choose thresholds, or change the original experiment outputs.

From the repository root, with the base requirements installed:

```bash
python -m trial_outcomes.uncertainty \
  --input-dir outputs/final \
  --output-dir outputs/uncertainty \
  --n-resamples 2000 --confidence 0.95 --seed 42
```

Use a new or empty output directory. `--phases I II III` selects phases; each phase has its own reproducible random stream, so analyzing one phase alone produces the same numbers as analyzing it alongside the others. Input rows are sorted by NCT ID before resampling.

## Inputs and outputs

Each input `phase_*` directory must contain:

- `test_predictions.csv`: unique, nonempty NCT IDs, binary labels containing both outcomes, and complete probability columns for `final_platt`, `area_heuristic`, and the selected uncalibrated model. All probabilities must be finite and in [0, 1].
- `selection.json`: the existing training-CV selection record; its `model` field identifies the uncalibrated probability column. The command never selects a model from test scores.
- The optional `hint_recomputed` probability column enables comparisons with the released HINT predictions on the same trials. If absent, the command warns and records that HINT is unavailable. If present but incomplete, the command rejects the input rather than silently changing the cohort. Published aggregate HINT metrics cannot be bootstrapped without per-trial predictions.

| Output | Contents |
| --- | --- |
| `metrics_ci.csv` | Point estimates and confidence bounds for AP, ROC-AUC, and Brier score for each evaluated model and phase |
| `comparisons_ci.csv` | Paired differences between Platt and HINT, the area heuristic, and the selected raw model |
| `paired_comparisons.png` | AP differences versus benchmarks and Brier improvement after calibration, with intervals |
| `analysis_metadata.json` | Source-file hashes, selected models, class counts, settings, software versions, missing-HINT status, and interpretation limits |

The committed [example outputs](../outputs/uncertainty) use the command above on `outputs/final`. To reproduce them after checkout, choose another output directory, for example `--output-dir outputs/uncertainty-reproduction`.

## Statistical method

For each phase, sample trials with replacement separately within the failure and success classes, preserving their observed counts. Use **the same sampled trial indices for every model and metric in each replicate**. This preserves the pairing between predictions and prevents undefined ROC-AUC from single-class replicates. It also means the intervals condition on the observed test prevalence rather than allowing prevalence to vary.

Compute AP using scikit-learn's `average_precision_score`, ROC-AUC using `roc_auc_score`, and Brier loss using `brier_score_loss`. Point estimates use all original test rows. The percentile interval takes the lower and upper quantiles of the replicate scores; at 95% these are the 2.5th and 97.5th percentiles. For model comparisons, take those quantiles of the **within-replicate differences**, not differences between separately computed interval endpoints.

Every CSV difference is `model - reference`:

- Positive AP or ROC-AUC differences favor the model.
- Negative Brier differences favor the model, because Brier is a loss.
- The calibration figure flips the Brier difference to `raw - Platt`, so right of zero consistently means improvement in both panels.

A paired interval entirely above or below zero supports a directional difference under these assumptions. An interval containing zero means the analysis does not resolve the direction at that confidence level; it does **not** establish equivalence. These are pointwise intervals, without correction for multiple comparisons. No p-values or equivalence claims are produced.

## Limits

- These intervals describe test-sample uncertainty for fixed trained models and fixed calibration mappings. They do not include variability from training, tuning, or calibration fitting.
- They condition on observed class counts. They do not quantify future prevalence shifts, label errors, or the residual timing uncertainty in TOP's unversioned features.
- Trials are treated as independent within a phase. Related trials may violate that assumption. Phases are analyzed separately, with no pooled interval, because some NCT IDs appear in multiple phases.
- Very small or homogeneous samples can yield misleadingly narrow or degenerate bootstrap intervals. More resamples reduce Monte Carlo noise, not deficiencies in the underlying sample.
- This is a post-hoc uncertainty analysis of already selected models. Do not use these test comparisons to retune models, select a new winner, or optimize a funding threshold.

## Tests

```bash
python -m unittest discover tests
```

Tests cover paired resampling against a manual calculation, identical-model differences, metric direction, constant scores and imbalanced classes, reproducibility under row/model/phase reordering, invalid inputs, optional HINT handling, selection metadata, and preservation of input files.
