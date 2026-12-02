# Predicting Clinical Trial Success

AIPI 520 · Project 2 · Team 4: Vagiz Daudov, Alberto Gomez Soteres, Konur Nordberg

We built a model that estimates the probability that a clinical trial succeeds, using only information that would plausibly be available before the trial starts. We train one model per phase on the TOP benchmark and compare it against simple baselines and against HINT, a published deep learning model.

## Results at a glance

Test set: trials that started on or after January 1, 2014. AP is average precision (area under the precision–recall curve). Higher is better for both metrics.

| Phase | Test trials | Success rate | Our model (AP / ROC-AUC) | Therapeutic-area heuristic | HINT, released predictions |
| --- | ---: | ---: | --- | --- | --- |
| I | 627 | 55.3% | **0.700** / **0.647** | 0.620 / 0.592 | 0.635 / 0.564 |
| II | 1,654 | 55.5% | 0.685 / 0.644 | 0.643 / 0.611 | **0.691** / **0.646** |
| III | 1,146 | 75.0% | 0.843 / 0.676 | 0.820 / 0.624 | **0.868** / **0.721** |

Our model beats HINT in Phase I, matches it in Phase II and falls behind in Phase III. It beats the simple heuristic in every phase, though by less than we expected.

## 1. Problem and objective

Most drugs that enter clinical testing never reach patients. A study of more than 21,000 compounds estimated that only 13.8% of development programs end in approval, and 3.4% in oncology (Wong et al., 2019). A reliable early estimate of a trial's chances helps decide where to invest. Our **output** is a calibrated probability of success for each trial; the **outcome** we care about is better use of trial budgets, which Section 8 illustrates with a simple scenario.

## 2. Data

**TOP benchmark (labels and splits).** TOP is the clinical trial outcome dataset released with the HINT paper (Fu et al., 2022). Each row is a trial with its NCT ID, a binary outcome label, diseases with ICD-10 codes, drugs and the eligibility criteria text. TOP provides fixed train, validation and test files for each phase, split by time: training and validation trials completed before 2014 and test trials started on or after January 1, 2014. We use the files pinned at a fixed commit so the results are reproducible.

| Phase | Train | Validation | Test | Success rate (train → test) |
| --- | ---: | ---: | ---: | --- |
| I | 1,044 | 117 | 627 | 56.7% → 55.3% |
| II | 4,005 | 446 | 1,654 | 47.8% → 55.5% |
| III | 3,094 | 344 | 1,146 | 65.3% → 75.0% |

**ClinicalTrials.gov (enrichment).** We queried the ClinicalTrials.gov API v2 for all 11,601 unique trials to add design and sponsor information: planned enrollment, number of arms, allocation, masking, primary purpose, sites, countries and sponsor type. Section 4 explains why these fields did not end up in the final model.

## 3. Labeling approach

We used the existing TOP labels, which the benchmark authors obtained from IQVIA, instead of labeling trials ourselves. They are published and used by other models, which lets us compare against HINT on the same trials, and labeling thousands of trials by hand would have been slow and subjective.

We still checked that the labels make sense. Across the TOP phase files, 2,382 terminated trials are labeled as failures and only 88 as successes, and 250 of 252 withdrawn trials are failures. At the same time, 2,467 completed trials are labeled as failures, which shows the label measures the trial's result and not simply whether it finished. The main limitation is that IQVIA's exact definition of success is not documented.

## 4. Preventing leakage

Several fields in the data either contain the answer or come from after the trial started. Every exclusion is listed in [DECISIONS.md](DECISIONS.md).

- **Outcome proxies.** TOP's `status` and `why_stop` columns nearly reveal the label (trials with a stop reason are failures 2,403 times out of 2,478). Neither reaches the model.
- **Registry records updated after the trial started.** ClinicalTrials.gov serves the current version of each record, and almost every record we downloaded had been updated after the trial began. A field like enrollment changes from "estimated" to "actual" during the trial, and other fields can be amended. We only accepted a record if it was posted before the trial's start date. Only 17 trial-phase rows met that rule, so the registry features were almost entirely missing and the pipeline dropped them. We accepted a weaker model rather than one that uses information from the future. The code accepts archived pre-start versions through `--snapshots` if that history is collected.
- **Preprocessing inside the folds.** All preprocessing is part of one scikit-learn pipeline, fitted only on the training folds during cross-validation.
- **Trials in more than one phase.** 876 trials appear in two phase files (for example Phase 1/2 trials). We train a separate model per phase, and the code checks that no trial appears in more than one split within a phase.
- **One look at the test set.** Models are chosen by cross-validation, calibrated on the validation set and evaluated once on the test set.

TOP's own text, disease and drug fields are not versioned either. We use them, as the benchmark authors do, and treat the results as a retrospective benchmark; `--strict-prestart` removes them for anyone with archived records.

## 5. Features and pipeline

After the leakage rules, the model uses information that comes from TOP:

- **Therapeutic area:** the ICD-10 chapter of the first listed disease (for example neoplasms or endocrine and metabolic diseases).
- **Drugs:** number of distinct non-placebo interventions and whether the trial combines more than one.
- **Eligibility criteria:** word count, number of inclusion and exclusion items, and 32 text components from TF-IDF (single words and pairs of words) reduced with truncated SVD.

```
raw features → drop features >50% missing → impute → one-hot encode / standardize / TF-IDF + SVD
             → mutual-information filter (top 75%) → optional embedded selection → model
```

About 42 encoded features reach the model in each phase.

## 6. Models and selection

We started with two baselines and a reference model:

- **Zero rule:** predicts the training success rate for every trial.
- **Therapeutic-area heuristic:** predicts the training success rate of the trial's therapeutic area.
- **HINT:** the authors' released predictions, joined by NCT ID to our exact test trials, plus the numbers from the paper's Table 2.

Then we compared four models, each tuned with five-fold stratified cross-validation on the training set and selected by mean average precision:

| Model | What we tuned | Why we included it |
| --- | --- | --- |
| Logistic regression (L1) | Regularization strength | Simple, interpretable; L1 can drop weak features |
| Logistic regression (L2) | Regularization strength | Same, keeping all features with smaller weights |
| Random forest | Tree depth; with or without importance-based feature selection | Captures non-linear effects; bagging reduces variance |
| LightGBM | Number of leaves, learning rate | Gradient boosting, usually strong on tabular data |

All models use class weights. We did not try neural networks: tree-based models usually do as well or better on mid-sized tabular data, and they are easier to explain.

Random forest had the best cross-validation score in all three phases (mean AP 0.750, 0.686 and 0.845 for Phases I, II and III), so it is our final model in each phase.

## 7. Evaluation

We report average precision and ROC-AUC for ranking, the Brier score for probability quality, and F1 with a confusion matrix at a 0.5 threshold (all in `outputs/final/metrics.csv`). Accuracy alone would be misleading here: in Phase III, predicting "success" for every trial is already 75% accurate.

| Model | I · AP | I · ROC | II · AP | II · ROC | III · AP | III · ROC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Zero rule | 0.553 | 0.500 | 0.555 | 0.500 | 0.750 | 0.500 |
| Therapeutic-area heuristic | 0.620 | 0.592 | 0.643 | 0.611 | 0.820 | 0.624 |
| Logistic regression (L2) | 0.675 | 0.623 | 0.689 | 0.642 | 0.851 | 0.678 |
| LightGBM | 0.657 | 0.616 | 0.679 | 0.640 | 0.851 | 0.675 |
| **Random forest + Platt (final)** | **0.700** | **0.647** | 0.685 | 0.644 | 0.843 | 0.676 |
| HINT, released predictions | 0.635 | 0.564 | 0.691 | 0.646 | 0.868 | 0.721 |
| HINT, paper Table 2 (PR-AUC) | 0.567 | 0.576 | 0.629 | 0.645 | 0.811 | 0.723 |

In Phase III, logistic regression scores slightly higher than random forest on the test set. We kept random forest because it won in cross-validation; switching after looking at the test set would make the test score optimistic. The HINT paper reports slightly different test sizes for Phases II and III (1,653 and 1,140), so we treat the recomputed HINT scores on our exact test trials as the main comparison.

**Calibration.** We fitted Platt scaling on the validation set and compared it with isotonic regression. Platt scaling improved the Phase III Brier score from 0.198 to 0.182 and made Phases I and II slightly worse (0.232 to 0.234). The Phase III calibration plot shows the model still underestimates success, which matches the jump in success rate from 65% in training to 75% in test.

<p align="center">
  <img src="outputs/final/phase_II/roc_pr.png" alt="Phase II ROC and precision–recall curves" width="760">
</p>
<p align="center">
  <img src="outputs/final/phase_III/reliability.png" alt="Phase III calibration curve" width="380">
</p>

**Model complexity.** The [validation curve](outputs/final/phase_II/validation_curve.png) shows the random forest memorizing the training folds as depth grows (training AP reaches 1.0) while the held-out score levels off around 0.68 in Phase II. Deeper trees did not hurt held-out performance, but they did not add much either.

## 8. What the model learned

**The strongest signal was a writing template, not medical content.** SHAP values and random forest importance both rank the second text component first in every phase. When we looked at its top words, one side was "no concurrent", "since prior", "disease characteristics" and "no prior radiotherapy", which matches an older format found in many National Cancer Institute trial records. The other side was "screening", "subjects" and "visit", the wording more common in recent records. In training, trials written with the old template succeed far less often (25–30% against 51–68% for the rest), but this template almost disappears after 2014: it appears in 6–11% of training trials and in 3 of 3,427 test trials. The model is partly learning when and how the record was written rather than anything about the treatment. Because almost no test trial uses the template, this shortcut does little harm to the test scores, but it means the top feature in the importance plots is not a real driver of success.

**Oncology is large, unsuccessful and hard to rank.** Cancer is the largest therapeutic area in every phase of our test data. Its trials succeed less often than most (44%, 46% and 58% in Phases I–III), and the model ranks them only slightly better than chance (ROC-AUC 0.54–0.59). Endocrine and metabolic trials do much better (80%, 75% and 90% success). This is in line with Wong et al. (2019), who found the lowest approval rate in oncology.

**A simple funding scenario.** As an illustration only, suppose a sponsor reviews every trial with a predicted probability below 0.5, that each avoided failure saves $10M and each wrongly deferred success costs $10M.

| Phase | Trials deferred | Failures among them | Successes among them | Net value |
| --- | ---: | ---: | ---: | ---: |
| I | 182 | 99 | 83 | +$160M |
| II | 707 | 391 | 316 | +$750M |
| III | 165 | 72 | 93 | −$210M |

Under these assumptions the model adds value in Phases I and II and loses value in Phase III, where most trials succeed. A real decision would need actual costs and a threshold chosen for each phase.

## 9. Course concepts in practice

**Start simple, then justify complexity.** Measuring the zero rule and the therapeutic-area heuristic first showed how much machine learning really adds: 0.62 AP for the heuristic against 0.70 for our final model in Phase I.

**Leakage decides whether the results mean anything.** Our most important decisions were about what not to use: the outcome proxies, the post-start registry records and any preprocessing fitted outside the training folds.

**Pipelines make the right thing easy.** With every step in one scikit-learn pipeline, cross-validation refitted the text model, scaler and feature selection on each fold automatically.

**Complexity has to be measured.** We compared L1 and L2 regularization, tuned depth and leaves by cross-validation, and used a validation curve to see where extra complexity stopped paying off.

**Ensembles fit this data best.** Both ensembles beat the linear models in cross-validation in every phase, and bagging did slightly better than boosting.

**Ranking and probability are different problems.** Because our output is a probability, we used precision–recall, ROC and the Brier score instead of accuracy, and calibrated with Platt scaling.

**Interpretation is a way to find problems.** Comparing coefficients, random forest importance and SHAP is how we found the writing-template shortcut in Section 8.

## 10. Limitations and next steps

- **No trial design or sponsor features.** The most useful next step is to collect archived pre-start versions of each registry record (ClinicalTrials.gov keeps a history of changes) and pass them through `--snapshots`.
- **Template shortcut.** Removing standard headings and template phrases from the eligibility text before vectorizing would force the model to rely on content.
- **Label definition.** IQVIA's definition of success is not documented, so we cannot fully check what the model is predicting.
- **Time order inside the training set.** Cross-validation shuffles training trials instead of respecting their order in time. The test split is time-based, but the cross-validation scores are probably a little optimistic. In Phase I, for example, the test AP (0.700) is below the cross-validation AP (0.750).
- **Registry dates.** For about 8% of training trials, the current registry gives a completion date after the 2014 cutoff, probably because dates were revised later. The `--verified-time` option reruns the experiment on trials whose dates are consistent with the split.
- **Fixed threshold and assumed costs.** The 0.5 threshold and the funding scenario are illustrations, not recommendations.

## Reproducing the results

### Install

Use Python 3.11 or 3.12. From the project directory:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-optional.txt
```

`requirements.txt` installs the base environment (scikit-learn gradient boosting and permutation explanations). `requirements-optional.txt` adds LightGBM and SHAP, which the reported results use.

### Run

```bash
python -m trial_outcomes
```

The first run downloads the pinned TOP split files, the HINT authors' released predictions and the ClinicalTrials.gov records into `data/`. Later runs reuse them.

```bash
# Reuse local caches and write to a specific new directory
python -m trial_outcomes --offline --output-dir outputs/reproduction

# Run a single phase with TOP features and no registry
python -m trial_outcomes --offline --registry off --phases I

# Keep only rows whose registry dates support the published temporal cutoff
python -m trial_outcomes --offline --registry required --verified-time

# Change the assumptions of the funding scenario
python -m trial_outcomes --offline --funding-threshold 0.4 --trial-cost 5000000 --missed-success-cost 12000000
```

Use `--help` for the remaining options. `--registry required` stops on a registry download or cache error. If the HINT prediction file is missing, the published benchmark row is still reported.

### Archived registry versions

Archived public versions can be passed with `--snapshots path/to/records.jsonl`. Each line must contain a public `posted_date` and a ClinicalTrials.gov API v2 `protocolSection` with `identificationModule.nctId`. Include the archived start date in `statusModule.startDateStruct.date` when available. Multiple versions per trial are accepted, and the newest eligible version is used.

```bash
python -m trial_outcomes --snapshots data/snapshots.jsonl --strict-prestart --verified-time
```

Strict pre-start mode evaluates only trials with eligible records and uses archived eligibility and intervention fields. It needs both outcome classes in every split and at least five trials of each outcome in training. The coverage audit is written even if this check fails.

### Tests

```bash
python -m unittest discover tests
```

The tests check the snapshot date rules, that actual enrollment and unversioned fields never enter strict mode, and that sponsor history never counts future trials.

### Outputs

The run reported above is in [outputs/final](outputs/final).

| Output | Contents |
| --- | --- |
| `data_summary.csv`, `feature_provenance.csv`, `temporal_audit.csv` | Cohort sizes, success rates, registry coverage, source dates and cutoff checks |
| `status_leakage_audit.csv`, `stop_reason_leakage_audit.csv`, `cross_phase_ids.csv` | Outcome-proxy counts and NCT IDs shared across phases |
| `metrics.csv`, `funding_scenarios.csv` | Test results and scenario values for each phase |
| `phase_*/test_predictions.csv`, `metrics_by_area.csv`, `test_errors.csv` | Per-trial scores, results by therapeutic area and misclassified trials |
| `phase_*/*_cv.csv`, `selection.json`, `feature_availability.csv` | Grid search results, chosen model and training missingness |
| `phase_*/roc_pr.png`, `reliability.png`, `confusion_matrix.png`, `validation_curve.png` | Evaluation figures |
| `phase_*/*_importance.csv`, `shap_*.csv`, `explanation_trials.csv` | Logistic regression coefficients, random forest importance and SHAP explanations |
| `phase_*/model.joblib` | Fitted pipeline with both calibration mappings |

Each saved model exposes `predict_proba(features)` for Platt-calibrated probabilities and `probabilities(features)` for raw, Platt and isotonic scores. Its input is the first DataFrame returned by `trial_outcomes.features.make_features`, built with the same source settings used in training.

### Repository structure

```
trial_outcomes/
  __main__.py        command-line entry point; runs the three phase experiments
  data.py            TOP download, ClinicalTrials.gov queries, snapshot and date rules
  features.py        feature construction and custom pipeline steps
  models.py          baselines, cross-validated model search, calibration
  evaluation.py      metrics, figures, funding scenario
  interpretation.py  coefficients, importance, SHAP and permutation explanations
tests/               leakage tests
outputs/final/       results reported in this README
DECISIONS.md         detailed log of data, leakage and modeling decisions
```

## References

- Fu, T., Huang, K., Xiao, C., Glass, L. M., & Sun, J. (2022). HINT: Hierarchical interaction network for clinical-trial-outcome predictions. *Patterns*, 3(4), 100445. https://doi.org/10.1016/j.patter.2022.100445
- TOP benchmark data and released HINT predictions: https://github.com/futianfan/clinical-trial-outcome-prediction (non-commercial use only; pinned at commits `d1f5c4a` for the data and `81e1861` for the predictions)
- ClinicalTrials.gov API v2: https://clinicaltrials.gov/data-api/api
- Wong, C. H., Siah, K. W., & Lo, A. W. (2019). Estimation of clinical trial success rates and related parameters. *Biostatistics*, 20(2), 273–286. https://doi.org/10.1093/biostatistics/kxx069
- Lundberg, S. M., & Lee, S.-I. (2017). A unified approach to interpreting model predictions. *Advances in Neural Information Processing Systems 30*.
- AIPI 520: Modeling Process & Algorithms, course materials.
