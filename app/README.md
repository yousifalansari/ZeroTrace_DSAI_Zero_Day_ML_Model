# ZeroTrace demo app

An interactive Streamlit front end for the project. It asks whether a detector trained on known attack families can
flag an attack family it never saw. It reads the final results in `results/final/` and uses the same `zerotrace`
package, data checks, hyperparameters and seed as the report, so every number it shows matches the report.

## Run it

From the repository root:

```bash
pip install -r app/requirements.txt      # or the root requirements.txt / requirements-lock.txt
streamlit run app/streamlit_app.py
```

Streamlit opens http://localhost:8501. The first load reads and verifies the two UNSW-NB15 partitions in `data/`,
which takes a few seconds; after that, every view is cached.

## What each tab does

| Tab | What you can do |
|---|---|
| Overview | Read the research question, how E1 and E2 differ, and the 10-seed headline results |
| Results explorer | Plot recall, false-positive rate, ROC-AUC, average precision, F1 or precision for every held-out category and model, with ±1 SD over seeds and, for recall, the E1 value of the same category. Tables of every value and all 300 runs sit under the chart |
| Detector lab | Choose a model and E1 or any E2 setting, then set the threshold by hand or with one of the report's training-only rules (default 0.5, max F1 on validation, 1% validation false alarms). Recall, FPR, precision, ROC-AUC, the confusion matrix, the flagged share per test class and the score distribution update at once. For E2 the tab also shows how much recall the same model type had on that category when it was in training |
| Score flows | Score sampled test flows or an uploaded CSV with the 42 UNSW-NB15 flow columns. Each flow gets a probability and verdict, and you can download the results. A 5-row template shows the format |
| Data | Class counts before and after cleaning, exact-duplicate shares, cleaning totals and file digests |

## How it stays faithful to the report

- The Detector lab uses the stored test probabilities of the 30 seed-42 runs (`results/final/seed42_probs.parquet`),
  the same runs behind the report's single-seed figures and tables.
- "Retrain and compare" refits the selected run with `zerotrace.fit_fixed`: cleaned training data, seed 42, and
  the hyperparameters that cross-validation chose for that run (from `results/final/runs.csv`). It then compares the
  new test probabilities with the stored ones. With the pinned library versions the largest difference is 0. Each
  model trains in about 1 to 2 seconds on a laptop.
- Score flows trains the selected model the same way on first use and keeps it in memory.
- The Overview and Results explorer read `results/final/runs.csv` directly.
- `tests/test_app.py` renders the app headlessly and checks the retrain result.

## Files

| File | Purpose |
|---|---|
| `streamlit_app.py` | The user interface (tabs, charts, controls) |
| `core.py` | Data loading, result summaries, retraining, evaluation and upload checks; no Streamlit code, so it can be imported and tested on its own |
| `requirements.txt` | Pinned packages for the demo (the model libraries match `requirements-lock.txt`) |

## Deploy to Streamlit Community Cloud

1. Push the repository to GitHub (the data files in `data/` are part of it).
2. At share.streamlit.io choose **New app**, pick the repository and branch, and set the main file path to
   `app/streamlit_app.py`.
3. Under advanced settings choose Python 3.12. Community Cloud installs `app/requirements.txt` automatically because
   it sits next to the entry point.

## Limits

The demo shows detectors trained on one benchmark. A held-out UNSW-NB15 category stands in for a novel attack, but
a high score here does not mean a model would catch real zero-day traffic on another network. Uploaded flows must
use the UNSW-NB15 feature definitions; flows from other tools or sensors are outside what these models were trained
on.
