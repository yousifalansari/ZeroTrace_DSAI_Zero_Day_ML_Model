# ZeroTrace: Can supervised detectors flag attack families they never saw?

DSAI 310 final project (American University of Bahrain, Fall 2026): Yousif Alansari, Ahmed Hazeem, Sayed Ahmed.

We train binary network-attack classifiers (Logistic Regression, Random Forest, XGBoost) on the UNSW-NB15
benchmark and compare two settings:

- **E1 (reference):** all nine attack categories are in training; test on the full official test set.
- **E2 (leave-one-attack-category-out):** one category is removed from training; test on normal traffic plus
  that unseen category. Repeated for each of the nine categories.

Final report: [`report/DSAI310_Final_Report.pdf`](report/DSAI310_Final_Report.pdf) (Word version alongside it).
All figures (PNG + vector PDF for the poster): [`figures/final/`](figures/final/).

> Scope: E2 holds out a *category label* on one benchmark. It is a controlled proxy for novelty, not proof that a
> model protects a live network from real zero-day attacks.

## 1. Setup (once)

Python 3.12 is recommended (the reported results were produced with it).

```bash
git clone https://github.com/yousifalansari/ZeroTrace_DSAI_Zero_Day_ML_Model.git
cd ZeroTrace_DSAI_Zero_Day_ML_Model
python3.12 -m venv .venv
source .venv/bin/activate                 # Windows: .venv\Scripts\activate
pip install -r requirements-lock.txt      # exact versions behind the report
# macOS only, if XGBoost complains about OpenMP:  brew install libomp
```

## 2. Data

The two official partitions are already in `data/` (`train.csv`, `test.csv`). Every script checks their shape,
per-category counts and SHA-256 digests before running:

| File | Rows | Columns | SHA-256 |
|---|---:|---:|---|
| `data/train.csv` | 175,341 | 45 | `bec7dd5ec88dc2a0ccc7a07879d338395ed7421750f675fd0339e07dfe0648fa` |
| `data/test.csv` | 82,332 | 45 | `734fe6642edf758f7c94d7d9149426b49d202fe8e7bf0bef47392489c3c0a559` |

To restore them, download UNSW-NB15 from the official page (https://research.unsw.edu.au/projects/unsw-nb15-dataset)
or the Kaggle mirror (https://www.kaggle.com/datasets/dhoogla/unswnb15) and save the 175,341-row partition as
`data/train.csv` and the 82,332-row partition as `data/test.csv` (some archives swap the file names, so go by row
count). The large raw corpus files (`UNSW-NB15_1.csv` to `_4.csv`, `NUSW-NB15_GT.csv`) are not used by any script
and are not stored in the repository; they are available from the same official page.

## 3. Run it

| What | Command | Time (10-core laptop) |
|---|---|---|
| Unit tests (data integrity, no leakage, exact PR02 reproduction) | `python -m pytest -q` | ~15 s |
| Smoke test of the whole pipeline on a small sample | `python run_final.py --stage all --quick` | ~3 min |
| **Everything** (tests, all experiments, tables, figures) | `python reproduce_all.py` | ~1 h |
| One experiment stage | `python run_final.py --stage main` (or `threshold`, `ablation`, `neardup`, `errors`, `iforest`, `stats`, `features`, `timing`) | 1-35 min |
| Rebuild report numbers and tables | `python summarize_final.py` | ~30 s |
| Rebuild all figures | `python make_figures.py` | ~1 min |
| Rebuild the report, PDF + Word (needs [Tectonic](https://tectonic-typesetting.github.io) and [pandoc](https://pandoc.org)) | `bash report/build_report.sh` | ~30 s |
| Exploratory notebook | `jupyter notebook PR02_UNSW_NB15_workflow.ipynb` | |
| Rebuild the trifold poster (needs Node.js; `cd poster && npm install` once) | `python poster/export_numbers.py && PYTHONPATH=. python poster/make_poster_figures.py && node poster/build_poster.js` | ~1 min |

`run_final.py --stage main` resumes where it stopped if interrupted.

### Seeing results in the terminal

```bash
column -s, -t < results/final/runs.csv | less -S                                    # every run
python -c "import pandas as pd; r=pd.read_csv('results/final/runs.csv'); print(r[r.seed==42][['model','category','recall','fpr']].to_string())"
open figures/final/fig10_e2_recall_by_category.png                                  # macOS
```

## 4. What is in the repository

| Path | Contents |
|---|---|
| `zerotrace/` | Shared package: data checks and cleaning (`data.py`), fold-local feature pipeline (`features.py`), models and CV (`models.py`), metrics (`metrics.py`) |
| `run_final.py` | All final experiments: 10 seeds x 3 models x (E1 + 9 E2) with CV, thresholds, ablation, near-duplicates, error analysis, Isolation Forest, significance tests, timing |
| `summarize_final.py` | Collects every reported number into `results/final/report_data.json` and `report/numbers.tex` (so the report text never contains hand-typed numbers) |
| `make_figures.py` | The 24 report/poster figures |
| `reproduce_all.py` | One command for everything |
| `tests/` | pytest suite |
| `results/final/` | Final machine-readable results (`runs.csv` = every E1/E2 run; `run_manifest.json` = versions, seeds, hashes) |
| `figures/final/` | Final figures (`.png` and `.pdf`) |
| `report/` | IEEE-format LaTeX source, generated tables/numbers, PDF and Word versions of the final report |
| `poster/` | Trifold poster (`ZeroTrace_Poster.pptx`, 121 x 91 cm: 30 / 61 / 30 cm panels) and the scripts that build it from `results/final/` |
| `run_pr02.py`, `results/pr02/`, `figures/pr02/`, `Progress_Report_02.*`, `build_pr02_report.py`, `generate_pr02_*` | Progress Report 2 record (same pipeline, seeds 42/7/21) |
| `PR02_UNSW_NB15_workflow.ipynb` | Exploratory analysis and initial Logistic Regression workflow |
| `project resources/` | Course guideline, proposal, Progress Report 1 |

## 5. Method in one paragraph

Training data are cleaned (67,601 exact duplicates and 458 conflicting-label rows removed; the test set is never
cleaned). Inside every fit and CV fold, the pipeline adds four flow features, prunes |r| > 0.95 pairs, applies
log1p to skewed features, standardises, and one-hot encodes `proto`/`service`/`state` with rare values grouped.
Hyperparameters are chosen by 3-fold stratified CV on F1 using training data only; the test threshold is 0.5
unless a threshold rule is chosen on a training-only validation split. `attack_cat` and `id` never enter the model.
