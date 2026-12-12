"""Export report/numbers.tex (generated from results/final) as plain-text JSON for the poster."""
import json, os, re
from pathlib import Path

os.chdir(Path(__file__).resolve().parents[1])  # paths below are relative to the repository root
tex = Path("report/numbers.tex").read_text()
out = {}
for k, v in re.findall(r"\\newcommand\{\\(\w+)\}\{(.*)\}\s*$", tex, re.M):
    v = v.replace("\\%", "%").replace("\\textless{}\\,$10^{-6}$", "< 10⁻⁶").replace("\\_", "_")
    out[k] = v
Path("poster/numbers.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
print(len(out), "numbers")

# threshold-stage rows (models refit on 80% of training) for the poster's operating-point table
import pandas as pd
th = pd.read_csv("results/final/threshold_results.csv")
for m, tag in [("XGBoost", "XGB"), ("Random Forest", "RF"), ("Logistic Regression", "LR")]:
    for rule, rt in [("default_0.5", "Def"), ("val_FPR_1pct", "Low")]:
        a = th[(th.model == m) & (th.heldout == "All") & (th.rule == rule)].iloc[0]
        f = th[(th.model == m) & (th.heldout == "Fuzzers") & (th.rule == rule)].iloc[0]
        e2 = th[(th.model == m) & (th.heldout != "All") & (th.rule == rule)]
        out[f"P{tag}{rt}T"] = f"{a.threshold:.3f}"
        out[f"P{tag}{rt}Recall"] = f"{a.test_recall:.3f}"
        out[f"P{tag}{rt}Fpr"] = f"{a.test_fpr:.3f}"
        out[f"P{tag}{rt}Fp"] = f"{int(a.test_fp):,}"
        out[f"P{tag}{rt}E2"] = f"{e2.test_recall.mean():.3f}"
        out[f"P{tag}{rt}Fuzz"] = f"{f.test_recall:.3f}"
Path("poster/numbers.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
print(len(out), "numbers incl. threshold rows")
