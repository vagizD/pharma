# Data and model decisions

## Leakage audit

The model input is an allowlist in `trial_outcomes/features.py`. The table records exclusions and the limited use of audit fields.

| Excluded from model inputs | Reason and allowed use |
| --- | --- |
| TOP `label` | Outcome used for training and evaluation. |
| TOP `status` and `why_stop`; registry overall status, verification date and stop reason | Outcome proxies. The two audit CSVs count their association with the label. |
| Actual enrollment and participant flow | Measurements made during or after recruitment. Only estimated enrollment from a dated pre-start version can be a predictor. |
| Primary and overall completion dates, results dates, presence of results, posted outcome results | Post-start information. Current actual completion is used only to audit or filter the train/validation cohort by the published cutoff. |
| Current start and posting dates | Dates used to check point-in-time availability and audit the split. Planned start year comes from the accepted pre-start version. |
| NCT ID, phase and split | NCT ID is the join and audit key. Phase selects an independent model. Split controls fit and evaluation. |
| Raw disease text, ICD-10 strings and drug names | Model features are the first valid ICD chapter and the count of listed non-control interventions. In strict mode ICD chapter requires matching condition sets in TOP and the archived record. |
| TOP `smiless`, titles, raw sponsor name, investigator identities, detailed site locations and all other registry fields | Outside the feature allowlist. Normalized sponsor name is a key for historical counts. Site names and locations are used to deduplicate and count sites and countries. |
| Raw eligibility document | Used to derive counts and fitted TF-IDF/SVD components. The raw string itself does not reach the classifier. |
| Raw features over 50% missing | Excluded independently inside each training fold. The final refit's exclusions appear in `feature_availability.csv`. |

## Feature provenance

- Use the latest posting whose upper date bound precedes both the earliest current start date and the archived planned start date when available. Month and year dates represent intervals. Same-day versions are excluded.
- The current public API serves current records. A snapshot updated after the start cannot supply pre-start design, sponsor, text or intervention features. The `--snapshots` input accepts separately obtained dated versions.
- The default run fills absent registry text and intervention names from TOP. TOP does not provide amendment timestamps for its original disease, drug and eligibility fields. Treat that mode as a retrospective benchmark with residual timing uncertainty. The strict mode removes the unverified proxies and reports the resulting cohort coverage.
- `combination_proxy` means more than one distinct non-control intervention name. It can include drugs studied in separate arms. Criteria counts measure list items under recognizable inclusion/exclusion headings and are missing for unstructured sections.
- Sponsor experience counts earlier planned starts with the same normalized sponsor among training records in the phase. Counts use an earlier trial's latest possible planned start and the index trial's earliest possible start. Sponsor outcome rates would require historical label publication dates, which the benchmark lacks.

## Splits, models and scores

- Preserve the pinned TOP phase files. Duplicate IDs within a phase are rejected. A trial can appear in two phase models. The registry audit shows which current dates agree with the published January 1, 2014 cutoff. Registry dates may have changed since TOP was built. `--verified-time` keeps only registry-confirmed rows, using actual completion before the cutoff for train/validation and start on or after it for test. Completion is a bound on label availability. TOP does not document when its retrospective labels would first have been available.
- The zero rule assigns every trial its phase's training prevalence, which predicts the majority class at 0.5. The therapeutic-area heuristic uses training prevalence within each phase and ICD chapter, with phase prevalence for unseen chapters.
- Fit imputation, scaling, one-hot encoding, TF-IDF/SVD, mutual-information selection and sponsor counts in the training folds. L1 regularization can zero coefficients. The RF grid also compares an embedded importance selector against retaining all features selected by mutual information.
- Tune by mean average precision in five stratified training folds with seed 42. Refit the winner on TOP train. Fit Platt and isotonic mappings on TOP valid. Use Platt for the final probability, with isotonic as a comparison. Test is used for evaluation once the model and calibration are fixed.
- `average_precision` is the step-weighted precision–recall summary used for tuning. `pr_auc` integrates the precision–recall curve by trapezoids. The latter is left blank for constant scores because interpolation to precision 1 at recall 0 inflates the score. Classification results use a fixed threshold of 0.50. Subgroup discrimination metrics are blank for single-class cohorts.
- `hint_recomputed` uses the authors' released probabilities joined by NCT ID to the exact evaluated test rows. The additional `HINT (published)` row comes from Table 2 of the paper. The paper's Phase II and III test sizes differ slightly from the public CSVs. [Released predictions](https://github.com/futianfan/clinical-trial-outcome-prediction/tree/81e1861c03acb3e01d2d99b932c7d8b55d57e149/results), [HINT paper](https://doi.org/10.1016/j.patter.2022.100445)
- SHAP explains the selected model's raw probability or log-odds, as labeled in the CSV. The global summary uses up to 200 seeded test rows. The local examples favor the highest-confidence false positive and false negative and a correctly classified trial. The permutation fallback uses held-out AP decreases globally and single-feature median replacements locally.
- The funding scenario defers trials with Platt probability below the configured threshold. The gross estimate multiplies deferred failures by the assumed avoidable cost. The net estimate subtracts the assumed opportunity cost of each deferred success. These are retrospective scenarios under user-set assumptions.
