"""Single-fit training and prediction time per model (seed-42 parameters, E1, one CPU thread)."""
import os, json, time
os.environ["FINAL_NJOBS"] = "1"
import run_final as rf
tr, te = rf.data(); P = rf.seed42_params(); rows = []
for m in rf.MODELS:
    _, p, met = rf.fit_fixed(m, tr, te, 42, P[(m, "All")])
    rows.append({"model": m, "fit_s": met["fit_s"], "pred_s": met["pred_s"]}); print(rows[-1], flush=True)
json.dump(rows, open("results/final/timing.json", "w"), indent=1)
