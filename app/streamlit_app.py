"""ZeroTrace interactive demo: can a supervised detector flag an attack family it never saw in training?

Run from the repository root:
    streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import time

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

import core as C

st.set_page_config(page_title="ZeroTrace: unseen-attack detection demo", layout="wide")

MARK = "#7f7f7f"  # reference marks: at least 4:1 contrast on both the light and the dark theme
MODEL_SCALE = alt.Scale(domain=C.MODELS, range=[C.COLORS[m] for m in C.MODELS])


# ------------------------------------------------------------------------------------------- cached loads
@st.cache_resource(show_spinner="Loading and verifying the UNSW-NB15 partitions...")
def partitions():
    return C.load_partitions()


@st.cache_data(show_spinner=False)
def runs():
    return C.runs()


@st.cache_data(show_spinner=False)
def summary():
    return C.seed_summary(C.runs())


@st.cache_data(show_spinner=False)
def e1_cat():
    return C.e1_category_recall()


@st.cache_resource(show_spinner="Loading the stored seed-42 test scores...")
def stored():
    return C.stored_scores()


@st.cache_data(show_spinner=False)
def rules():
    return C.threshold_rules()


@st.cache_resource(show_spinner=False, max_entries=12)
def trained(model: str, cat: str):
    _, tr, te, _ = partitions()
    return C.train(model, cat, tr, te)


def chart(c: alt.Chart) -> alt.Chart:
    # Text and grid colours come from Streamlit's light/dark theme; only layout is set here.
    return c.configure_legend(orient="top", labelFontSize=12).configure_view(strokeWidth=0)


def pct(x: float) -> str:
    return f"{100 * x:.1f}%"


# --------------------------------------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown("### ZeroTrace")
    st.caption("DSAI 310 final project, American University of Bahrain, Fall 2026")
    st.markdown("Yousif Alansari, Ahmed Hazeem, Sayed Ahmed  \nInstructor: Dr. Maqbool Khan")
    st.markdown(f"[Code and report on GitHub]({C.REPO_URL})")
    st.divider()
    st.caption("Dataset: UNSW-NB15 official partitions (175,341 training and 82,332 test flows). All numbers come "
               "from `results/final/` or are recomputed live with the same `zerotrace` pipeline as the report.")
    st.caption("E2 holds out a dataset label on one benchmark. It is a controlled proxy for novelty, not evidence "
               "that a model would stop real zero-day attacks on a live network.")

st.title("Detecting previously unseen network attacks")
st.markdown("**Research question.** Can a supervised detector trained on known attack families flag an attack "
            "family it has never seen as malicious, and how far do its detection and false-alarm rates fall from "
            "the conventional closed-set test?")

tab_over, tab_res, tab_lab, tab_score, tab_data = st.tabs(
    ["Overview", "Results explorer", "Detector lab", "Score flows", "Data"])

S = summary()
E1 = S[S.experiment == "E1"].set_index("model")
E2 = S[S.experiment == "E2"]
E1C = e1_cat()

# -------------------------------------------------------------------------------------------- overview
with tab_over:
    left, right = st.columns(2)
    with left:
        st.subheader("Two ways to test a detector")
        st.markdown(
            "- **E1, conventional test.** All nine attack categories are in training, and the model is scored on "
            "the full official test set. This is how most published UNSW-NB15 results are measured.\n"
            "- **E2, leave one attack category out.** One category is removed from training, and the model is "
            "scored on normal traffic plus that unseen category. This is repeated for all nine categories.\n\n"
            "Each of Logistic Regression (baseline), Random Forest and XGBoost is run 10 times (seeds) in each "
            "of the 10 settings: 300 runs, every one tuned by 3-fold cross-validation on training data only.")
    with right:
        st.subheader("Headline results (mean of 10 seeds, threshold 0.5)")
        fz = E2[E2.category == "Fuzzers"].set_index("model")
        rows = []
        for m in C.MODELS:
            e1fz = E1C[(E1C.model == m) & (E1C.category == "Fuzzers")]["mean"].iloc[0]
            rows.append({"Model": C.SHORT[m], "E1 recall": E1.loc[m, "recall_mean"], "E1 FPR": E1.loc[m, "fpr_mean"],
                         "Fuzzers, seen": e1fz, "Fuzzers, unseen": fz.loc[m, "recall_mean"]})
        head = pd.DataFrame(rows)
        st.dataframe(head.style.format({c: "{:.3f}" for c in head.columns if c != "Model"}), hide_index=True,
                     width="stretch")
        st.caption("FPR: share of normal test flows flagged. Fuzzers, seen: recall on Fuzzers test flows in E1. "
                   "Fuzzers, unseen: recall when Fuzzers is held out of training (E2).")
        lo, hi = head["Fuzzers, unseen"].min(), head["Fuzzers, unseen"].max()
        f_lo, f_hi = E2.fpr_mean.min(), E2.fpr_mean.max()
        st.markdown(f"Most unseen categories are still flagged, but **Fuzzers** recall falls to "
                    f"**{lo:.3f} to {hi:.3f}** once Fuzzers is held out. False alarms on normal traffic stay "
                    f"between **{f_lo:.2f} and {f_hi:.2f}** across the E2 runs (E1: "
                    f"{E1.fpr_mean.min():.2f} to {E1.fpr_mean.max():.2f}). The Results explorer shows every "
                    f"category.")
    st.image(str(C.FIGURES / "fig01_workflow.png"), caption="Workflow: data audit, cleaning, fold-local "
             "preprocessing, E1 and E2 experiments and the additional analyses.", width="stretch")

# -------------------------------------------------------------------------------------------- results
with tab_res:
    st.subheader("E2 results for every held-out category")
    c1, c2 = st.columns([1, 2])
    metric = c1.selectbox("Metric", list(C.METRICS), format_func=C.METRICS.get)
    models = c2.multiselect("Models", C.MODELS, default=C.MODELS)
    d = E2[E2.model.isin(models)].copy()
    d["mean"], d["sd"] = d[f"{metric}_mean"], d[f"{metric}_sd"]
    d["lo"], d["hi"] = d["mean"] - d["sd"], d["mean"] + d["sd"]
    order = list(E2[E2.model == "XGBoost"].sort_values("recall_mean").category)
    base = alt.Chart(d).encode(
        x=alt.X("category:N", sort=order, title="Held-out category", axis=alt.Axis(labelAngle=-30)),
        xOffset=alt.XOffset("model:N", sort=C.MODELS))
    bars = base.mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3, size=14).encode(
        y=alt.Y("mean:Q", title=f"{C.METRICS[metric]} (mean of 10 seeds)", scale=alt.Scale(domain=[0, 1])),
        color=alt.Color("model:N", scale=MODEL_SCALE, sort=C.MODELS, title=None),
        tooltip=[alt.Tooltip("model:N", title="Model"), alt.Tooltip("category:N", title="Held out"),
                 alt.Tooltip("mean:Q", title="Mean", format=".3f"), alt.Tooltip("sd:Q", title="SD", format=".3f"),
                 alt.Tooltip("seeds:Q", title="Seeds")])
    err = base.mark_rule(color=MARK, strokeWidth=1.5).encode(y="lo:Q", y2="hi:Q")
    layers = [bars, err]
    if metric == "recall":
        ref = E1C[E1C.model.isin(models) & E1C.category.isin(C.CATEGORIES)].rename(columns={"mean": "e1"})
        layers.append(alt.Chart(ref).mark_tick(color=MARK, thickness=3, size=14).encode(
            x=alt.X("category:N", sort=order), xOffset=alt.XOffset("model:N", sort=C.MODELS), y="e1:Q",
            tooltip=[alt.Tooltip("model:N", title="Model"), alt.Tooltip("category:N", title="Category"),
                     alt.Tooltip("e1:Q", title="E1 recall for this category", format=".3f")]))
    st.altair_chart(chart(alt.layer(*layers).properties(height=380)), width="stretch")
    note = ("Bars: E2 mean over 10 seeds; whiskers: ±1 SD. ")
    if metric == "recall":
        note += "Grey ticks: recall for the same category in E1, when the category was in training."
    elif metric == "fpr":
        note += "The false-positive rate is measured on the 37,000 normal test flows of each E2 test set."
    st.caption(note)
    tbl = d.pivot(index="category", columns="model", values="mean").reindex(order)
    sd = d.pivot(index="category", columns="model", values="sd").reindex(order)
    show = tbl.copy().astype(object)
    for m in tbl.columns:
        show[m] = [f"{a:.3f} ± {b:.3f}" for a, b in zip(tbl[m], sd[m])]
    with st.expander("Table view (mean ± SD over 10 seeds)", expanded=False):
        st.dataframe(show, width="stretch")
    with st.expander("E1 reference results (all categories in training)"):
        e1t = E1[[f"{k}_mean" for k in C.METRICS]].rename(columns=lambda c: C.METRICS[c[:-5]])
        st.dataframe(e1t.style.format("{:.3f}"), width="stretch")
    with st.expander("All 300 runs"):
        st.dataframe(runs(), width="stretch", hide_index=True)

# ----------------------------------------------------------------------------------------------- lab
with tab_lab:
    st.subheader("Pick a model and a setting, then move the alarm threshold")
    st.caption("Scores are the stored seed-42 test probabilities from the reported runs, so every change below is "
               "instant. Use the retrain button to rebuild the same model from scratch and check that it gives the "
               "same scores.")
    a, b, c = st.columns([1, 1.4, 1.2])
    model = a.selectbox("Model", C.MODELS, index=2, key="lab_model")
    cat = b.selectbox("Setting", C.SCENARIOS, index=C.SCENARIOS.index("Fuzzers"), format_func=C.scenario_label,
                      key="lab_cat")
    R = rules()
    rr = R[(R.model == model) & (R.heldout == cat)].set_index("rule")
    preset = c.radio("Threshold rule", list(C.RULES) + ["custom"], format_func=lambda r: C.RULES.get(r, "Custom"),
                     horizontal=False, key="lab_rule")
    if preset == "custom":
        t = st.slider("Threshold (flag a flow as an attack when its probability is at least this)", 0.01, 0.99,
                      0.50, 0.01, key="lab_t")
    else:
        t = float(rr.loc[preset, "threshold"])
        st.markdown(f"Threshold **{t:.3f}**" + ("" if preset == "default_0.5" else
                    " (chosen on a validation split cut from the training data only; no test data used)."))

    _, tr, te, _ = partitions()
    prob = C.scores_for(stored(), model, cat)
    m = C.evaluate(te, prob, t)
    k = st.columns(5)
    held = "attacks" if cat == "All" else f"unseen {cat}"
    k[0].metric(f"Recall on {held}", f"{m['recall']:.3f}")
    k[1].metric("False-positive rate", f"{m['fpr']:.3f}", help="Share of normal test flows flagged as attacks.")
    k[2].metric("Precision", f"{m['precision']:.3f}")
    k[3].metric("ROC-AUC", f"{m['roc_auc']:.3f}", help="Threshold-free ranking quality.")
    k[4].metric("False alarms", f"{m['fp']:,}", help=f"Out of {m['fp'] + m['tn']:,} normal test flows.")
    if cat != "All":
        e1p = C.scores_for(stored(), model, "All")
        e1rows = te.loc[e1p.index]
        e1rec = float((e1p[e1rows[C.CATEGORY] == cat] >= t).mean())
        delta = m["recall"] - e1rec
        st.info(f"When **{cat}** was part of training (E1), the same model type flagged **{pct(e1rec)}** of "
                f"{cat} test flows at this threshold. Held out, it flags **{pct(m['recall'])}** "
                f"({100 * delta:+.1f} percentage points).")
    if preset != "custom":
        rep = rr.loc[preset]
        st.caption(f"Report, threshold table: this rule gave test recall {rep.test_recall:.3f} and FPR "
                   f"{rep.test_fpr:.3f} for a model refit without the validation split, so it can differ slightly "
                   "from the numbers above.")

    g1, g2 = st.columns([1.6, 1])
    with g1:
        sub = te.loc[prob.index]
        dist = pd.DataFrame({"prob": prob.to_numpy(), "Traffic": np.where(sub[C.TARGET] == 1,
                             "Attack" if cat == "All" else f"{cat} (unseen)", "Normal")})
        dist["bin"] = (np.minimum(dist.prob, 0.9999) * 40).astype(int) / 40
        h = dist.groupby(["Traffic", "bin"]).size().rename("n").reset_index()
        h["share"] = h.n / h.groupby("Traffic").n.transform("sum")
        h["bin_end"] = h["bin"] + 1 / 40
        traffic = sorted(h.Traffic.unique(), key=lambda s: s != "Normal")
        hist = alt.Chart(h).mark_bar(opacity=.75, binSpacing=1).encode(
            x=alt.X("bin:Q", bin="binned", title="Predicted attack probability", scale=alt.Scale(domain=[0, 1])),
            x2="bin_end:Q",
            y=alt.Y("share:Q", title="Share of flows (square-root scale)", stack=None, scale=alt.Scale(type="sqrt"),
                    axis=alt.Axis(format="%")),
            color=alt.Color("Traffic:N", scale=alt.Scale(domain=traffic, range=["#257de0", "#f47230"]), title=None),
            tooltip=[alt.Tooltip("Traffic:N"), alt.Tooltip("bin:Q", title="From", format=".3f"),
                     alt.Tooltip("n:Q", title="Flows", format=","), alt.Tooltip("share:Q", format=".1%")])
        rule = alt.Chart(pd.DataFrame({"t": [t]})).mark_rule(color=MARK, strokeDash=[4, 3], strokeWidth=2).encode(
            x="t:Q", tooltip=[alt.Tooltip("t:Q", title="Threshold", format=".3f")])
        st.altair_chart(chart((hist + rule).properties(height=300, title="Score distribution on the test set")),
                        width="stretch")
        st.caption("Flows to the right of the dashed line are flagged. Attack flows left of it are missed; "
                   "normal flows right of it are false alarms.")
    with g2:
        cm = pd.DataFrame([[m["tn"], m["fp"]], [m["fn"], m["tp"]]], index=["True normal", "True attack"],
                          columns=["Predicted normal", "Predicted attack"])
        st.markdown("**Confusion matrix**")
        st.dataframe(cm.style.format("{:,}"), width="stretch")
        st.markdown("**Flagged share by test class**")
        st.dataframe(C.flagged_by_class(te, prob, t).style.format({"Flows": "{:,}", "Flagged as attack": "{:,}",
                                                                   "Share flagged": "{:.1%}"}),
                     hide_index=True, width="stretch")

    st.divider()
    st.markdown("**Reproduce this run from scratch**")
    st.caption(f"Refits {model} on the cleaned training data "
               + ("(all categories)" if cat == "All" else f"without {cat}")
               + f" with seed 42 and the CV-chosen hyperparameters {C.best_params(model, cat)}, then compares its "
               "test probabilities with the stored ones.")
    if st.button("Retrain and compare", key="lab_retrain"):
        t0 = time.perf_counter()
        _, new, fit_s = trained(model, cat)
        diff = float(np.abs(new.loc[prob.index].to_numpy() - prob.to_numpy()).max())
        st.success(f"Retrained in {fit_s:.1f} s ({time.perf_counter() - t0:.1f} s including the cache). Largest "
                   f"difference from the stored scores over {len(prob):,} test flows: {diff:.2e}.")

# --------------------------------------------------------------------------------------------- scoring
with tab_score:
    st.subheader("Score individual flows")
    st.caption("Pick test flows (or upload your own in the UNSW-NB15 column format) and see what a detector says. "
               "The model is trained on first use, which takes a few seconds, and is then kept in memory.")
    _, tr, te, _ = partitions()
    cols = C.input_columns(te)
    a, b, c = st.columns([1, 1.4, 1])
    s_model = a.selectbox("Model", C.MODELS, index=2, key="sc_model")
    s_cat = b.selectbox("Detector trained for", C.SCENARIOS, index=C.SCENARIOS.index("Fuzzers"),
                        format_func=C.scenario_label, key="sc_cat")
    s_t = c.slider("Threshold", 0.01, 0.99, 0.50, 0.01, key="sc_t")
    src = st.radio("Flows", ["Sample from the official test set", "Upload a CSV file"], horizontal=True)
    flows = None
    if src.startswith("Sample"):
        x, y, z = st.columns([1.4, 1, 1])
        classes = x.multiselect("Test classes", list(C.EXPECTED_CLASSES), default=["Normal", s_cat]
                                if s_cat != "All" else ["Normal", "Fuzzers", "Exploits"], key="sc_classes")
        n = y.number_input("Flows per class", 1, 500, 10, key="sc_n")
        seed = z.number_input("Random seed", 0, 10_000, 0, key="sc_seed")
        if classes:
            pool = te[te[C.CATEGORY].isin(classes)]
            flows = pd.concat([g.sample(min(int(n), len(g)), random_state=int(seed))
                               for _, g in pool.groupby(C.CATEGORY, sort=False)])
    else:
        tmpl = te.sample(5, random_state=1)[cols].to_csv(index=False).encode()
        st.download_button("Download a 5-row template", tmpl, "zerotrace_flows_template.csv", "text/csv")
        up = st.file_uploader("CSV with the 42 UNSW-NB15 flow columns (extra columns are ignored)", type="csv")
        if up is not None:
            flows = pd.read_csv(up)
            problems = C.check_upload(flows, cols)
            if problems:
                for p in problems:
                    st.error(p)
                flows = None
    if flows is not None and len(flows):
        pipe, _, _ = trained(s_model, s_cat)
        out = C.score(pipe, flows, cols, s_t)
        k = st.columns(3)
        k[0].metric("Flows scored", f"{len(out):,}")
        k[1].metric("Flagged as attack", f"{(out.verdict == 'Attack').sum():,}")
        if C.TARGET in out:
            k[2].metric("Agree with the true label", pct(float(((out.verdict == "Attack") == (out[C.TARGET] == 1))
                                                               .mean())))
            if s_cat != "All" and C.CATEGORY in out and (out[C.CATEGORY] == s_cat).any():
                st.caption(f"{s_cat} flows here were never seen in this model's training data.")
        show = out.join(flows[[c for c in ("proto", "service", "state", "sbytes", "dbytes", "sttl") if c in flows]])
        st.dataframe(show.style.format({"attack_probability": "{:.3f}"}).background_gradient(
            subset=["attack_probability"], cmap="Blues", vmin=0, vmax=1), width="stretch")
        st.download_button("Download the scores", out.to_csv().encode(), "zerotrace_scores.csv", "text/csv")

# ------------------------------------------------------------------------------------------------ data
with tab_data:
    st.subheader("The data behind every result")
    tr_raw, tr, te, info = partitions()
    k = st.columns(4)
    k[0].metric("Training flows (official)", f"{info['input_rows']:,}")
    k[1].metric("Exact duplicates removed", f"{info['input_rows'] - info['after_exact_duplicate_removal']:,}")
    k[2].metric("Conflicting-label rows removed", f"{info['conflicting_label_rows_removed']:,}")
    k[3].metric("Test flows (never cleaned)", f"{len(te):,}")
    cc = C.class_counts()
    long = cc.melt(id_vars="class", value_vars=["train", "train_clean", "test"], var_name="Partition", value_name="n")
    long["Partition"] = long.Partition.map({"train": "Train (raw)", "train_clean": "Train (cleaned)",
                                            "test": "Test"})
    parts = ["Train (raw)", "Train (cleaned)", "Test"]
    bars = alt.Chart(long).mark_bar(cornerRadiusEnd=3, size=9).encode(
        y=alt.Y("class:N", sort=list(cc["class"]), title=None),
        yOffset=alt.YOffset("Partition:N", sort=parts),
        x=alt.X("n:Q", title="Flows", axis=alt.Axis(format=",")),
        color=alt.Color("Partition:N", sort=parts, scale=alt.Scale(domain=parts,
                        range=["#257de0", "#9dc8f7", "#00b894"]), title=None),
        tooltip=["class:N", "Partition:N", alt.Tooltip("n:Q", format=",")])
    st.altair_chart(chart(bars.properties(height=420)), width="stretch")
    dup = C.duplicates().set_index("class").train_dup_share
    st.caption(f"Generic loses {pct(dup['Generic'])} of its training rows to exact duplicates, the most of any "
               "class. The test partition is left as published so results stay comparable with other work."
               if dup.idxmax() == "Generic" else
               f"{dup.idxmax()} has the largest share of exact duplicates in training ({pct(dup.max())}). The test "
               "partition is left as published so results stay comparable with other work.")
    with st.expander("Table view: class counts and duplicate shares"):
        st.dataframe(cc.merge(C.duplicates(), on="class"), hide_index=True, width="stretch")
    mf = C.manifest()
    st.markdown(f"Files are checked against their SHA-256 digests (`{mf['train_sha256'][:12]}...`, "
                f"`{mf['test_sha256'][:12]}...`). Results were produced with Python {mf['python']}, scikit-learn "
                f"{mf['scikit_learn']} and XGBoost {mf['xgboost']}. See the repository README for download links "
                "and the full reproduction steps.")
