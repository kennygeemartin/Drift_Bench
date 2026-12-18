# XAI-DriftBench executable research package

This package accompanies the manuscript **XAI-DriftBench: Evaluating the Reliability of Explainable AI Under Concept and Data Distribution Drift** (4 November 2026).

## Scope

Three bundled public scikit-learn classification datasets (Breast Cancer Wisconsin, Wine, and Digits) are evaluated with Logistic Regression, Random Forest, and Extra Trees for seeds 42, 123, and 2026. Four synthetic stress scenarios are run over seven windows per model/seed. This is an artificial benchmark, **not** a temporal validation on naturally evolving live records. In particular, the conditional-label negative control cannot be detected by feature-only methods when inputs are unchanged.

## Execution

Use Python 3.13 with versions matching `results/software.json`. From the repository root, create an isolated environment, install the requirements, then run:

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python run_experiments.py
python make_workflow.py
```

The first script recreates the CSV result files, configurations, and output figures; the second creates the workflow figure. The experiments use bundled dataset loaders and do not download additional datasets or require private credentials. Expect numeric variation if changing scikit-learn or SHAP versions.

## Output files

* `results/baseline_metrics.csv`: unmodified held-out results and raw/calibrated ECE for 27 fits.
* `results/window_metrics.csv`: all 756 dataset/model/seed/scenario/time-window metric rows.
* `results/alert_events.csv`: earliest detection times, breach times, strict early-warning indicators.
* `results/faithfulness.csv`: local explanation feature-masking sensitivity comparison.
* `results/configuration.json`: seeds, sample sizes, per-run fixed feature groups and thresholds.
* `results/software.json`: runtime versions.
* `figures/`: methodology workflow and measured-result graphics.
* `experiment_log.txt`: original execution log supplied with the reproducibility package.

The manuscript draft and its document-formatting scripts are not included in this public research-code repository.

## Interpretation and disclosure

Explanations were computed for the uncalibrated base classifier, while reported probabilities were temperature-scaled on held-out validation. ESI measures the distribution of normalized absolute attributions rather than causal explanation faithfulness. ECE requires labels and is not available as a label-free live-monitoring statistic. The feature perturbation is a synthetic data-distribution stress test and is not proof of pure covariate shift. Baseline windows reuse the held-out data; do not interpret empirical prechange alarm rates as verified production false-positive rates.

## Before journal submission

The authors must confirm affiliations, author contributions, funding declarations, ethical statements, and disclosure of AI assistance; verify the final reference metadata; and ideally rerun the benchmark with independent longitudinal data and realistic label delays.
