# ZeroTrace: detecting previously unseen network attacks

DSAI 310 final project, American University of Bahrain, Fall 2026.
Team: Yousif Alansari, Ahmed Hazeem, Sayed Ahmed. Instructor: Dr. Maqbool Khan.

> **Research question.** Can a supervised detector trained on known attack families flag an attack family it has
> never seen as malicious, and how far do its detection and false-alarm rates fall from the conventional
> closed-set test?

Published UNSW-NB15 detectors report near-perfect scores, but they are tested on the same attack families they were
trained on. This project trains three binary detectors (Logistic Regression as the baseline, Random Forest and
XGBoost) and compares two evaluations:

- **E1, conventional test.** All nine attack categories are in training; the model is scored on the full official
  test set.
- **E2, leave one attack category out.** One category is removed from training; the model is scored on normal test
  traffic plus that unseen category. This is repeated for each of the nine categories.

Every setting is run with 10 seeds (300 runs). Preprocessing and hyperparameter tuning are fitted on training folds
only, and the official test labels are used only for final scoring.

| Deliverable | File |
|---|---|
| Final report (IEEE format, 8-page body) | [`report/DSAI310_Final_Report.pdf`](report/DSAI310_Final_Report.pdf), Word version [`report/DSAI310_Final_Report.docx`](report/DSAI310_Final_Report.docx) |
| Trifold poster (121 x 91 cm) | [`poster/ZeroTrace_Poster.pptx`](poster/ZeroTrace_Poster.pptx), preview [`poster/ZeroTrace_Poster_preview.pdf`](poster/ZeroTrace_Poster_preview.pdf) |
| Interactive demo | [`app/`](app/), run with `streamlit run app/streamlit_app.py` |
| Every result as a table | [`results/final/`](results/final/) |
| Every figure (PNG and vector PDF) | [`figures/final/`](figures/final/) |

## Results

### E1: all attack categories in training

Mean ± SD over 10 seeds, threshold 0.5, full official test set (45,332 attack and 37,000 normal flows).

| Model | Recall | False-positive rate | Precision | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.980 ± 0.000 | 0.335 ± 0.000 | 0.782 | 0.870 | 0.965 |
| Random Forest | 0.986 ± 0.001 | 0.271 ± 0.001 | 0.817 | 0.893 | 0.979 |
| XGBoost | 0.986 ± 0.000 | 0.249 ± 0.002 | 0.829 | 0.901 | 0.985 |

### E2: recall on the category that was held out of training

Mean over 10 seeds, threshold 0.5. Each test set is the 37,000 normal test flows plus every test flow of the
held-out category.

| Held-out category | Logistic Regression | Random Forest | XGBoost |
|---|---:|---:|---:|
| Fuzzers | **0.489** | **0.469** | **0.425** |
| Analysis | 0.927 | 0.995 | 0.973 |
| Exploits | 0.908 | 0.978 | 0.988 |
| Shellcode | 0.987 | 0.990 | 0.993 |
| Generic | 0.910 | 0.994 | 0.996 |
| DoS | 0.979 | 0.997 | 0.998 |
| Reconnaissance | 0.992 | 0.979 | 0.998 |
| Backdoor | 0.991 | 1.000 | 1.000 |
| Worms | 1.000 | 1.000 | 1.000 |
| Mean of the nine | 0.909 | 0.933 | 0.930 |

![E2 recall by held-out category](figures/final/fig10_e2_recall_by_category.png)

### Main findings

1. Eight of the nine attack families stay detectable when they are absent from training. Mean held-out recall
   (0.909 to 0.933) is only 0.055 to 0.067 below the E1 result and is stable across the 10 seeds.
2. Fuzzers is the exception. Its recall falls from about 0.91 in E1 to 0.42 to 0.49 when it is held out, and
   XGBoost, the best E1 model, does worst on it.
3. Much of the Fuzzers drop comes from the held-out models flagging fewer normal flows: the false-positive rate is
   0.06 to 0.17 when Fuzzers is held out. Lowering the threshold until the false-alarm rate matches E1 recovers
   0.794 to 0.878 of Fuzzers. The flows still missed are two-way sessions that sit next to normal traffic in
   feature space.
4. The default threshold flags 0.249 to 0.335 of normal test flows. A threshold chosen on training-only validation
   data (1% validation false alarms) lowers XGBoost's E1 rate to 0.027 with recall 0.893, at the cost of held-out
   recall.
5. Duplicate, near-duplicate and TTL-shortcut audits, a feature ablation and an Isolation Forest baseline show that
   the findings do not come from repeated records or a single testbed field.

The report covers the threshold study, overlap audit, Fuzzers error analysis, significance tests, ablation, anomaly
baseline and timing in full.

## Repository layout

```
.
├── README.md                  this file
├── requirements.txt           everything (experiments, tests, report, notebook, demo), minimum versions
├── requirements-lock.txt      exact versions behind the reported results
├── pyproject.toml             installs the zerotrace package (pip install -e .)
├── reproduce_all.py           one command: tests, every experiment, tables, figures, report
│
├── zerotrace/                 shared package used by every script and the demo
│   ├── config.py              constants: categories, expected counts, models, seeds
│   ├── data.py                loading, shape/count/SHA-256 checks, training-set cleaning, E2 split
│   ├── features.py            engineered features and fold-local preprocessing (FlowFeatures)
│   ├── models.py              model pipelines, CV grids, fit/evaluate
│   └── metrics.py             metrics, Wilson intervals, McNemar test
│
├── scripts/
│   ├── run_final.py           all final experiments (stages: main, threshold, ablation, neardup, errors,
│   │                          iforest, stats, features, timing)
│   ├── summarize_final.py     every reported number -> results/final/report_data.json and report/numbers.tex
│   ├── make_figures.py        the 24 report and poster figures
│   └── pr02/                  Progress Report 2 record (runner, figure scripts, Word report builder)
│
├── app/                       Streamlit demo (own requirements.txt and README)
├── tests/                     pytest suite: data integrity, no leakage, exact PR02 reproduction, demo smoke test
├── notebooks/                 exploratory analysis notebook and its extra requirements
│
├── data/
│   ├── train.csv, test.csv    official UNSW-NB15 partitions used by every script
│   └── raw/                   original dataset files: feature descriptions, event list, dataset description
│
├── results/
│   ├── final/                 final results: runs.csv (all 300 runs), seed-42 test scores, every analysis table
│   ├── pr02/                  Progress Report 2 results
│   └── eda/                   tables written by the exploratory notebook
├── figures/
│   ├── final/                 final figures (PNG + PDF)
│   ├── pr02/                  Progress Report 2 figures
│   └── eda/                   exploratory notebook figures
│
├── report/                    LaTeX source, generated tables and numbers, build scripts, PDF and Word report
├── poster/                    poster build scripts (Python + Node.js), assets and the PPTX
└── docs/
    ├── course/                course project guideline
    ├── proposal/              project proposal
    └── progress_reports/      Progress Reports 1 and 2
```

## Replicating the results

### 1. Install

Python 3.12 was used for every reported result. Python 3.11 or later runs the code, but exact numbers are only
guaranteed with the lock file.

```bash
git clone https://github.com/yousifalansari/ZeroTrace_DSAI_Zero_Day_ML_Model.git
cd ZeroTrace_DSAI_Zero_Day_ML_Model
python3.12 -m venv .venv
source .venv/bin/activate                 # Windows: .venv\Scripts\activate
pip install -r requirements-lock.txt      # exact versions behind the report
# or: pip install -r requirements.txt     # everything, minimum versions (adds the notebook packages)
# macOS only, if XGBoost cannot find OpenMP:  brew install libomp
```

`pip install -e .` installs `zerotrace` as a package, but the scripts do not need it: each one adds the repository
root to its import path and can be run from any directory.

### 2. Data

The two official partitions are already in `data/`. Every script checks their shape, per-category counts and
SHA-256 digests before it runs:

| File | Rows | Columns | SHA-256 |
|---|---:|---:|---|
| `data/train.csv` | 175,341 | 45 | `bec7dd5ec88dc2a0ccc7a07879d338395ed7421750f675fd0339e07dfe0648fa` |
| `data/test.csv` | 82,332 | 45 | `734fe6642edf758f7c94d7d9149426b49d202fe8e7bf0bef47392489c3c0a559` |

To restore them, download UNSW-NB15 from the official page (https://research.unsw.edu.au/projects/unsw-nb15-dataset)
or the Kaggle mirror (https://www.kaggle.com/datasets/dhoogla/unswnb15). Save the 175,341-row partition as
`data/train.csv` and the 82,332-row partition as `data/test.csv`; some archives swap the two file names, so go by
row count. `data/raw/` holds the original partition files, the feature descriptions and the dataset description.
The large raw capture files (`UNSW-NB15_1.csv` to `_4.csv`, `NUSW-NB15_GT.csv`) are not used by any script and are
not stored in the repository.

### 3. Run

| What | Command | Time (10-core laptop) |
|---|---|---|
| Unit tests | `python -m pytest -q` | ~25 s |
| Smoke test of the whole pipeline on a small sample | `python scripts/run_final.py --stage all --quick` | ~3 min |
| **Everything**: tests, all experiments, tables, figures, report | `python reproduce_all.py` | ~1 h |
| One experiment stage | `python scripts/run_final.py --stage main` (or `threshold`, `ablation`, `neardup`, `errors`, `iforest`, `stats`, `features`, `timing`) | 1 to 35 min |
| Rebuild report numbers and tables from the results | `python scripts/summarize_final.py` | ~30 s |
| Rebuild all figures | `python scripts/make_figures.py` | ~1 min |
| Interactive demo | `streamlit run app/streamlit_app.py` | starts in seconds |

`scripts/run_final.py --stage main` resumes where it stopped if interrupted. Quick-mode output goes to
`results/quick/` and never overwrites the final results.

The seven pipeline tests check the partitions and cleaning counts, that the E2 split removes the held-out
category, that no label column reaches a model and unseen categorical values are handled, the ablation switches,
that preprocessing is fitted on training data only, the metric code, and that the shared code reproduces the
Progress Report 2 seed-42 confusion counts exactly. The demo test renders the app and checks that a retrained model gives the stored
test scores.

### 4. Where the outputs go

| Output | Location |
|---|---|
| Every E1/E2 run (seed, model, category, metrics, chosen hyperparameters, timings) | `results/final/runs.csv` |
| Test probabilities of the 30 seed-42 runs | `results/final/seed42_probs.parquet` |
| Threshold, ablation, near-duplicate, error, Isolation Forest, significance, importance and timing tables | `results/final/*.csv` |
| Software versions, seeds and data digests | `results/final/run_manifest.json` |
| Every number quoted in the report | `results/final/report_data.json`, `report/numbers.tex` |
| Figures | `figures/final/` |

The report text contains no hand-typed results. Each number is a LaTeX macro written by
`scripts/summarize_final.py`, so rerunning the pipeline and rebuilding the report updates every figure, table and
sentence together.

## Interactive demo

```bash
pip install -r app/requirements.txt       # already covered by requirements.txt and requirements-lock.txt
streamlit run app/streamlit_app.py
```

The demo has five tabs:

- **Overview:** the question, the two evaluations and the headline results.
- **Results explorer:** any metric for every held-out category and model, with the seed spread and the E1
  reference.
- **Detector lab:** pick a model and a setting, then move the threshold or apply one of the report's training-only
  threshold rules. Recall, false alarms, the confusion matrix and the score distribution update instantly. A
  retrain button rebuilds the model from scratch and confirms that it gives the same test scores as the reported
  run.
- **Score flows:** sample test flows, or upload a CSV in the UNSW-NB15 format, and get a verdict for each flow.
- **Data:** class counts before and after cleaning, duplicate shares and file digests.

[`app/README.md`](app/README.md) covers the details and deployment to Streamlit Community Cloud.

## Method in brief

- **Cleaning.** Training data lose 67,601 exact duplicates and 458 rows whose feature vector appears with both
  labels (175,341 to 107,282 rows). The test set is never cleaned.
- **Features.** Inside every fit and CV fold, the pipeline adds four flow features, drops one of each pair with
  |r| > 0.95, applies log1p to skewed features, standardises, and one-hot encodes `proto`, `service` and `state`
  with rare values grouped.
- **Tuning.** Hyperparameters are chosen by 3-fold stratified CV on F1 using training data only.
- **Inputs.** `attack_cat` and `id` never enter a model.
- **Thresholds.** The test threshold is 0.5 unless a threshold rule is chosen on a validation split cut from the
  training data.
- **Uncertainty.** The report gives Wilson intervals, the 10-seed spread, McNemar tests and bootstrap intervals.

## Rebuilding the report and poster

The report needs [Tectonic](https://tectonic-typesetting.github.io) and [pandoc](https://pandoc.org); the page
numbers in the Word contents also need LibreOffice and poppler.

```bash
bash report/build_report.sh                # PDF + Word, from results/final/
```

The poster needs Node.js:

```bash
cd poster && npm install && cd ..          # once
python poster/export_numbers.py && python poster/make_poster_figures.py && node poster/build_poster.js
```

## Earlier project record

- `docs/proposal/` and `docs/progress_reports/` hold the proposal and Progress Reports 1 and 2.
- `scripts/pr02/run_pr02.py` reproduces the Progress Report 2 results (seeds 42, 7 and 21) into `results/pr02/`,
  and the test suite checks that the shared package still gives the same confusion counts.
- `notebooks/PR02_UNSW_NB15_workflow.ipynb` is the exploratory analysis and first Logistic Regression baseline. Run
  it from `notebooks/`; it writes to `figures/eda/` and `results/eda/`.

## Limitations

E2 holds out a dataset label on one benchmark. That makes it a controlled proxy for novelty, not proof that a model
protects a live network from real zero-day attacks. The UNSW-NB15 categories were generated on one testbed and are
not separated by time, network or attacker. The report's limitations section discusses this in full, along with
cross-category overlap and the testbed TTL artefact.

## Team

| Member | ID | Main responsibilities |
|---|---|---|
| Yousif Alansari | F2400202 | Research design, data audit and cleaning, pipeline and models, experiments and analyses, reproducibility, figures, report integration, poster, demo |
| Ahmed Hazeem | F2400204 | Problem framing and objectives, methodology write-up, meeting log, proofreading |
| Sayed Ahmed | F2400231 | Literature review and references, Isolation Forest baseline and significance tests, ethics and conclusions |

Appendix A of the report is the task log, with dates, owners, reviewers and commit evidence.

## Data source

UNSW-NB15 was created by the Cyber Range Laboratory at UNSW Canberra (N. Moustafa and J. Slay, "UNSW-NB15: a
comprehensive data set for network intrusion detection systems", MilCIS 2015). It is used here for academic,
non-commercial research under the dataset's terms.
