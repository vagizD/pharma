# Clinical trial outcome prediction

Train and evaluate separate success-probability models for TOP phases I, II, and III.

## Run

Use Python 3.11 or 3.12. From the project directory, install the dependencies once.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-optional.txt
```

Run the complete experiment with one command.

```bash
python -m trial_outcomes
```

The first run downloads the pinned TOP split CSVs, the HINT authors' released predictions, and public ClinicalTrials.gov data. Following runs reuse the files in `data/`. Install `requirements.txt` for the base environment with sklearn gradient boosting and permutation explanations.

```bash
# Reuse local caches and write to a specific new directory.
python -m trial_outcomes --offline --output-dir outputs/reproduction

# Run a single phase with TOP features and no registry.
python -m trial_outcomes --offline --registry off --phases I

# Keep only rows whose registry dates support the published temporal cutoff.
python -m trial_outcomes --offline --registry required --verified-time

# Set the assumptions for the retrospective funding scenario.
python -m trial_outcomes --offline --funding-threshold 0.4 --trial-cost 5000000 --missed-success-cost 12000000
```

Use `--help` to see the remaining options. `--registry required` stops on a registry download or cache error. A missing optional HINT prediction file leaves the published benchmark row available.

## Results

The verified three-phase benchmark run is available in [outputs/final](outputs/final).

| Output | Contents |
| --- | --- |
| `data_summary.csv`, `feature_provenance.csv`, `temporal_audit.csv` | Cohort sizes, success rates, registry coverage, source dates and cutoff checks |
| `status_leakage_audit.csv`, `stop_reason_leakage_audit.csv`, `cross_phase_ids.csv` | Target-proxy counts and NCT IDs shared across phases |
| `metrics.csv`, `funding_scenarios.csv` | Test results and scenario values for each phase |
| `phase_*/test_predictions.csv`, `metrics_by_area.csv`, `test_errors.csv` | Per-trial scores, subgroup metrics and misclassifications |
| `phase_*/*_cv.csv`, `selection.json`, `feature_availability.csv` | Grid search results, chosen model and training-only missingness |
| `phase_*/roc_pr.png`, `reliability.png`, `confusion_matrix.png`, `validation_curve.png` | Evaluation figures |
| `phase_*/*_importance.csv`, `shap_*.csv`, `explanation_trials.csv` | LR coefficients, RF importance and global/local explanations. Permutation files appear when used. |
| `phase_*/model.joblib` | Fitted pipeline and both calibration mappings |

Each model file exposes `predict_proba(features)` for Platt probabilities and `probabilities(features)` for raw, Platt and isotonic scores. Use the first DataFrame returned by `trial_outcomes.features.make_features` as input and apply the same source policy used during training.

## Archived registry versions

The benchmark run permits TOP's unversioned eligibility, disease and drug fields as retrospective proxies. Current registry design and sponsor fields require a version with a posting date strictly before the trial start. See [DECISIONS.md](DECISIONS.md) for provenance rules and cutoff limitations.

Pass archived public versions with `--snapshots path/to/records.jsonl`. Each line must contain a public `posted_date` and a ClinicalTrials.gov API v2 `protocolSection` with `identificationModule.nctId`. Include the archived start date in `statusModule.startDateStruct.date` when available. Multiple versions per trial are accepted. The newest eligible version wins.

```bash
python -m trial_outcomes --snapshots data/snapshots.jsonl --strict-prestart --verified-time
```

Strict pre-start mode evaluates only trials with eligible records and uses archived eligibility and intervention fields. It needs both outcome classes in all splits and at least five of each outcome in training. The coverage audit is written even when this check fails.

## Data and references

The project approach (`Project2_Final_Approach.pdf`) specifies TOP, ClinicalTrials.gov, and HINT. The assignment slides (`Project 2.pptx`) provide the project context. The pipeline downloads the data and predictions from their original sources.

- TOP supplies the binary outcome labels and phase-specific train, validation, and test splits. [Pinned split CSVs](https://github.com/futianfan/clinical-trial-outcome-prediction/tree/d1f5c4af4fe3fc1d967f226811fafbf46a51e2bc/data), [non-commercial usage agreement](https://github.com/futianfan/clinical-trial-outcome-prediction#benchmark-usage-agreement)
- ClinicalTrials.gov supplies study records joined to TOP by NCT ID. [ClinicalTrials.gov API v2](https://clinicaltrials.gov/data-api/api)
- The HINT authors supply per-trial test predictions and published comparison scores. [Pinned predictions](https://github.com/futianfan/clinical-trial-outcome-prediction/tree/81e1861c03acb3e01d2d99b932c7d8b55d57e149/results), [HINT paper and Table 2](https://doi.org/10.1016/j.patter.2022.100445)

The implementation adds a comparison on the exact same test trials. It joins the released HINT predictions by NCT ID and reports those scores as `hint_recomputed` in `metrics.csv`. The `HINT (published)` row uses the paper's Table 2. Its Phase I–III PR-AUC values are 0.567, 0.629, and 0.811, which differ from the values quoted in the approach PDF. The paper's Phase II and III test-set sizes also differ slightly from the released TOP splits. [HINT paper and Table 2](https://doi.org/10.1016/j.patter.2022.100445)
