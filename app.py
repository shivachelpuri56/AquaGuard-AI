"""AquaGuard AI — Water Quality Intelligence (Streamlit)."""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from aquaguard import guidelines as gl
from aquaguard import report
from aquaguard.inference import FEATURES, OPTIONAL, ValidationError, load_metadata, load_model, predict

st.set_page_config(page_title="AquaGuard AI", page_icon="💧", layout="wide")

NAVY, TEAL, MIST, AMBER = "#0B2545", "#0FA3A3", "#EEF5F9", "#C77700"
META = load_metadata()
PAGES = ["Dashboard", "Water Quality Prediction", "Model Performance", "About the Project", "Limitations & Disclaimer"]
DISCLAIMER = ("Educational screening output only. It is not a laboratory result or certification, and it cannot "
              "show that water is safe or unsafe to drink. Use certified laboratory testing for any real decision.")

st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;700;800&display=swap');
html, body, [class*="css"], .stMarkdown, button, input {{ font-family: 'Plus Jakarta Sans', sans-serif; }}
h1, h2, h3 {{ color: {NAVY}; letter-spacing: -0.01em; }}
section[data-testid="stSidebar"] {{ background: {NAVY}; }}
section[data-testid="stSidebar"] * {{ color: #E8F4F8 !important; }}
.hero {{ background: linear-gradient(120deg, {NAVY} 0%, #12507A 100%); color: #fff; padding: 2rem 2.2rem;
        border-radius: 14px; margin-bottom: 1.2rem; }}
.hero h1 {{ color: #fff; margin: 0 0 .4rem 0; font-size: 2rem; }}
.hero p {{ color: #CFE9EE; margin: 0; max-width: 62ch; }}
.card {{ background: {MIST}; border-left: 5px solid {TEAL}; border-radius: 10px; padding: 1rem 1.2rem; height: 100%; }}
.card .v {{ font-size: 1.7rem; font-weight: 800; color: {NAVY}; }}
.card .l {{ font-size: .85rem; color: #46607a; }}
.result {{ border-radius: 12px; padding: 1.2rem 1.4rem; margin-bottom: .8rem; }}
.res-pos {{ background: #E3F6F4; border: 2px solid {TEAL}; }}
.res-neg {{ background: #FFF3E0; border: 2px solid {AMBER}; }}
.result h2 {{ margin: 0; }}
.warnbar {{ background: #FFF8E1; border-left: 5px solid {AMBER}; padding: .7rem 1rem; border-radius: 8px; font-size: .92rem; }}
@media (max-width: 700px) {{ .hero h1 {{ font-size: 1.5rem; }} }}
</style>""", unsafe_allow_html=True)


def card(value, label):
    return f'<div class="card"><div class="v">{value}</div><div class="l">{label}</div></div>'


def disclaimer():
    st.markdown(f'<div class="warnbar"><b>Not a safety certification.</b> {DISCLAIMER}</div>', unsafe_allow_html=True)


# ---------------------------------------------------------------- Dashboard
def page_dashboard():
    st.markdown('<div class="hero"><h1>AquaGuard AI — Water Quality Intelligence</h1>'
                '<p>Enter nine water measurements and see how a trained classifier labels them, '
                'with reference values from drinking-water guidance alongside. An educational tool, not a lab test.</p></div>',
                unsafe_allow_html=True)
    h = META["historical_metrics"]["Logistic Regression"]
    c = st.columns(4)
    c[0].markdown(card(f"{META['dataset']['rows']:,}", "dataset samples"), unsafe_allow_html=True)
    c[1].markdown(card("9", "input measurements"), unsafe_allow_html=True)
    c[2].markdown(card("Logistic Regression", "deployed model"), unsafe_allow_html=True)
    c[3].markdown(card(f"{h['F1']:.3f}", "test F1-score (historical)"), unsafe_allow_html=True)
    st.write("")
    left, right = st.columns([3, 2])
    with left:
        st.subheader("How it works")
        st.markdown("1. Open **Water Quality Prediction** and enter the nine values, or load a sample.\n"
                    "2. The saved pipeline fills any blank pH, sulfate or trihalomethanes value with the **training median**, "
                    "scales the inputs, and classifies them.\n"
                    "3. Review the model output, its (uncalibrated) scores, and a comparison with published guideline values.")
        st.info("Honest expectations: the deployed model scores 52.4% test accuracy, below the 61.0% you would get by "
                "always answering “non-potable”. Read **Model Performance** and **Limitations** before drawing conclusions.")
    with right:
        cc = META["dataset"]["class_counts"]
        fig = go.Figure(go.Bar(x=["Non-potable (0)", "Potable (1)"], y=[cc["0"], cc["1"]], marker_color=[NAVY, TEAL]))
        fig.update_layout(title="Dataset class distribution", height=300, margin=dict(l=10, r=10, t=40, b=10),
                          yaxis_title="Samples")
        st.plotly_chart(fig, use_container_width=True)
    disclaimer()


# --------------------------------------------------------------- Prediction
HELP = {
    "ph": "Acidity/alkalinity, 0–14. WHO/EPA aesthetic range 6.5–8.5. May be left blank (training median used).",
    "Hardness": "Calcium and magnesium salts, mg/L as CaCO₃ equivalent.",
    "Solids": "Total dissolved solids (TDS), mg/L.",
    "Chloramines": "Chloramine disinfectant concentration, mg/L.",
    "Sulfate": "Dissolved sulfate, mg/L. May be left blank (training median used).",
    "Conductivity": "Electrical conductivity, µS/cm; reflects dissolved ions.",
    "Organic_carbon": "Total organic carbon, mg/L.",
    "Trihalomethanes": "Disinfection by-products, µg/L. May be left blank (training median used).",
    "Turbidity": "Cloudiness from suspended particles, NTU.",
}
STEP = {"ph": 0.1, "Hardness": 1.0, "Solids": 100.0, "Chloramines": 0.1, "Sulfate": 1.0, "Conductivity": 1.0,
        "Organic_carbon": 0.1, "Trihalomethanes": 1.0, "Turbidity": 0.1}


def load_sample(i):
    for f in FEATURES:
        st.session_state[f"in_{f}"] = META["samples"][i]["values"][f]
    st.session_state.pop("result", None)
    st.session_state.pop("error", None)


def reset_form():
    for f in FEATURES:
        st.session_state[f"in_{f}"] = None
    st.session_state.pop("result", None)
    st.session_state.pop("error", None)


def run_prediction():
    raw = {f: st.session_state.get(f"in_{f}") for f in FEATURES}
    try:
        st.session_state["result"] = predict(raw)
        st.session_state.pop("error", None)
    except ValidationError as e:
        st.session_state.pop("result", None)
        st.session_state["error"] = str(e)
    except Exception as e:  # unexpected: show a safe message
        st.session_state.pop("result", None)
        st.session_state["error"] = f"Prediction failed unexpectedly ({type(e).__name__}). Please check your inputs."


def page_prediction():
    st.title("Water Quality Prediction")
    st.caption("Fields marked optional may be left blank; the training median is then used.")
    st.write("**Demo mode:** load real dataset rows as sample input (the dataset label is shown, not a safety verdict).")
    sc = st.columns(len(META["samples"]))
    for i, s in enumerate(META["samples"]):
        sc[i].button(s["name"], key=f"samp{i}", on_click=load_sample, args=(i,), help=s["note"], use_container_width=True)

    rng = META["feature_ranges"]
    cols = st.columns(3)
    for i, f in enumerate(FEATURES):
        r = rng[f]
        label = f"{f} ({gl.UNITS[f]})" + (" — optional" if f in OPTIONAL else "")
        cols[i % 3].number_input(label, min_value=0.0, max_value=14.0 if f == "ph" else None, value=None,
                                 step=STEP[f], key=f"in_{f}", help=HELP[f],
                                 placeholder=f"typical {r['min']:.4g}–{r['max']:.4g}")
    b1, b2, _ = st.columns([1, 1, 3])
    b1.button("Predict", type="primary", on_click=run_prediction, use_container_width=True)
    b2.button("Reset", on_click=reset_form, use_container_width=True)

    if "error" in st.session_state:
        st.error(st.session_state["error"])
    res = st.session_state.get("result")
    if not res:
        st.info("Enter values and press **Predict**.")
        return
    show_result(res)


def show_result(res):
    with st.spinner("Computing…"):
        pos = res["predicted_class"] == 1
        st.markdown(f'<div class="result {"res-pos" if pos else "res-neg"}"><h2>Model output: {res["label"]}</h2>'
                    f'<p style="margin:.3rem 0 0 0">Dataset label {res["predicted_class"]} · {res["timestamp_utc"]} · '
                    f'model {res["model_version"]}</p></div>', unsafe_allow_html=True)
    disclaimer()
    for w in res["warnings"]:
        st.warning(w)
    if res["imputed"]:
        st.info("Blank value(s) replaced with the training median: " + ", ".join(res["imputed"]) + ".")

    c1, c2 = st.columns([2, 3])
    with c1:
        p = res["probabilities"]["Potable"]
        fig = go.Figure(go.Indicator(mode="gauge+number", value=p * 100, number={"suffix": "%"},
                                     title={"text": "Model score for “Potable”"},
                                     gauge={"axis": {"range": [0, 100]}, "bar": {"color": TEAL},
                                            "threshold": {"line": {"color": NAVY, "width": 3}, "value": 50}}))
        fig.update_layout(height=260, margin=dict(l=20, r=20, t=50, b=10))
        st.plotly_chart(fig, use_container_width=True)
        st.caption("Scores come from a class-weighted logistic regression and are **not calibrated** "
                   "probabilities of safety. Scores near 50% (typical here) mean the model is barely separating the classes.")
    with c2:
        st.write("**Class scores**")
        for k, v in res["probabilities"].items():
            st.progress(v, text=f"{k}: {v:.1%}")
        st.write("**What this means.** The model compared your values with patterns in 3,276 dataset samples and picked the "
                 "more likely dataset label. Real potability also depends on microbial, chemical, radiological and other "
                 "tests that these nine measurements do not cover.")

    st.subheader("Input summary and guideline comparison")
    rows = gl.compare(res["inputs"])
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    ratio = [(r["Parameter"], r["Value"] / gl.GUIDELINES[r["Parameter"]]["high"]) for r in rows
             if r["Value"] is not None and r["Parameter"] in gl.GUIDELINES]
    if ratio:
        fig = go.Figure(go.Bar(y=[a for a, _ in ratio], x=[b for _, b in ratio], orientation="h",
                               marker_color=[AMBER if b > 1 else TEAL for _, b in ratio]))
        fig.add_vline(x=1, line_dash="dash", line_color=NAVY, annotation_text="reference upper value")
        fig.update_xaxes(type="log", title="Your value ÷ reference upper value (log scale)")
        fig.update_layout(height=340, margin=dict(l=10, r=10, t=30, b=10))
        st.plotly_chart(fig, use_container_width=True)
        st.caption("Reference values are published guidance (see Limitations & Disclaimer for sources). "
                   "pH is judged against 6.5–8.5, so its bar is shown for scale only; see the table for its status.")

    d1, d2 = st.columns(2)
    d1.download_button("Download result (CSV)", report.result_to_csv(res), "aquaguard_prediction.csv", "text/csv")
    d2.download_button("Download summary (PDF)", report.result_to_pdf(res), "aquaguard_prediction.pdf", "application/pdf")
    st.caption("Exports are generated in your session only. AquaGuard does not store predictions or personal data.")


# -------------------------------------------------------------- Performance
def page_performance():
    st.title("Model Performance")
    st.caption("Historical results from the project notebook (80/20 stratified split, random_state=42, "
               f"n_test={META['split']['n_test']}). Re-running that split during this audit reproduced all 12 metrics to 3 decimals.")
    hm = pd.DataFrame(META["historical_metrics"]).T[["Accuracy", "Precision", "Recall", "F1"]]
    st.dataframe(hm.style.format("{:.3f}"), use_container_width=True)
    fig = go.Figure()
    for m, color in zip(hm.columns, [NAVY, "#12507A", TEAL, "#7FD6CF"]):
        fig.add_bar(name=m, x=hm.index, y=hm[m], marker_color=color)
    fig.update_layout(barmode="group", height=380, yaxis_range=[0, 1], margin=dict(l=10, r=10, t=30, b=10))
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Confusion matrices (test set)")
    st.caption("Recomputed during this project's audit by re-running the notebook's split; not part of the original report. "
               "Only the Logistic Regression pipeline is the saved artifact; RF/DT were refitted solely to draw these.")
    cols = st.columns(3)
    for col, (name, cm) in zip(cols, META["confusion_matrices_test"].items()):
        f = go.Figure(go.Heatmap(z=cm, x=["Pred 0", "Pred 1"], y=["True 0", "True 1"], text=cm,
                                 texttemplate="%{text}", colorscale=[[0, "#FFFFFF"], [1, TEAL]], showscale=False))
        f.update_layout(title=name, height=280, margin=dict(l=10, r=10, t=40, b=10), yaxis_autorange="reversed")
        col.plotly_chart(f, use_container_width=True)

    st.subheader("Why Logistic Regression is deployed")
    st.markdown(f"- **Criterion:** {META['selection_criterion']} Logistic Regression has the highest F1 (0.466) and the highest recall (0.531), "
                "so it finds the most potable-labelled samples; Random Forest has the highest accuracy (0.668).\n"
                "- **Trade-off:** its precision is lower (0.415): more than half of its “potable” outputs are wrong. "
                "Random Forest misses about 69% of potable-labelled samples (recall 0.309).\n"
                "- **Why not just accuracy?** The test set is 61% non-potable "
                f"(majority baseline accuracy {META['split']['majority_baseline_accuracy']:.3f}). A model that always says "
                "“non-potable” would beat the deployed model's 0.524 accuracy while being useless. Accuracy hides this; "
                "precision, recall and F1 expose it.\n"
                "- **Honest conclusion:** none of the three models is strong. The deployed model is the best of a weak set under a stated criterion, "
                "and the data likely lacks signal for reliable potability prediction.")


# -------------------------------------------------------------------- About
def page_about():
    st.title("About the Project")
    st.markdown("**Goal:** classify the dataset's Potability label (0/1) from nine water-quality measurements, "
                "as an educational ML project (VOIS AICTE Batch 2, 2026–2027).")
    st.subheader("Pipeline")
    st.code("water_potability.csv → stratified 80/20 split → SimpleImputer(median) → StandardScaler → "
            "LogisticRegression(class_weight='balanced') → joblib artifact → Streamlit app", language="text")
    st.subheader("Model artifact")
    pipe = load_model()
    st.json({"version": META["model_version"], "deployed_model": META["deployed_model"],
             "trained_with_sklearn": META["trained_with_sklearn"], "feature_order": list(pipe.feature_names_in_),
             "dataset_sha256": META["dataset_sha256"][:16] + "…", "training_medians": META["training_medians"]})
    st.subheader("Dataset")
    st.markdown("“Water Potability” (3,276 rows, 9 features + label), widely distributed on Kaggle as *Water Quality* "
                "by Aditya Kadiwal. Check the Kaggle page for the current licence and attribution terms. "
                "Missing values: pH 491, Sulfate 781, Trihalomethanes 162.")
    st.subheader("Privacy")
    st.markdown("No personal data is collected. Predictions live only in your browser session and are not stored.")


# -------------------------------------------------------------- Limitations
def page_limitations():
    st.title("Limitations & Disclaimer")
    disclaimer()
    st.markdown("""
- **Weak model.** Test accuracy 52.4%, F1 0.466; a constant “non-potable” answer scores 61.0% accuracy. Treat output as a curiosity, not a signal.
- **Class imbalance.** About 61% of samples are non-potable; the model uses class weighting, which shifts scores and makes them uncalibrated.
- **Incomplete inputs.** Safety depends on microbiology (e.g. E. coli), metals, nitrate, pesticides, radiological factors and more.
- **Dataset provenance.** Labels and sampling are not documented well enough to generalise to any real water source or regulation.
- **Missing values.** Blank pH, sulfate or THM values are replaced by training medians, which adds uncertainty.
- **Extrapolation.** Inputs outside the training range trigger a warning; model behaviour there is unreliable.
- **Reference values** are context only and may differ by country and edition.
""")
    st.subheader("Guideline references")
    for f, g in gl.GUIDELINES.items():
        st.markdown(f"- **{f}** — {g['source']}")
    st.markdown("- Hardness and organic carbon: no health-based numeric guideline.\n"
                "- Primary documents: WHO *Guidelines for Drinking-water Quality* (current edition); US EPA National Primary/Secondary "
                "Drinking Water Regulations; EU Drinking Water Directive (EU) 2020/2184. Verify current values before relying on them.")


# ----------------------------------------------------------------- Navigation
st.sidebar.markdown("## 💧 AquaGuard AI")
page = st.sidebar.radio("Navigate", PAGES, key="page", label_visibility="collapsed")
st.sidebar.caption(f"Model v{META['model_version']}")
{"Dashboard": page_dashboard, "Water Quality Prediction": page_prediction, "Model Performance": page_performance,
 "About the Project": page_about, "Limitations & Disclaimer": page_limitations}[page]()
