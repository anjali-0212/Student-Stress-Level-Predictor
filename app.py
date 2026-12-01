from pathlib import Path
from datetime import datetime, timezone
import io
import uuid
import platform

import sklearn
import joblib
import pandas as pd
import streamlit as st
import altair as alt

from src.recommendations import get_recommendations
from src.storage import database_status, get_predictions, save_prediction
from src.validation import FEATURES, dataset_feature_ranges, validate_inputs

# ---------------------------------------------------------
# Configuration and data loading
# ---------------------------------------------------------
ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "stress_model.joblib"
DATASET_PATH = ROOT / "dataset" / "student_lifestyle_dataset.csv"
METRICS_PATH = ROOT / "results" / "evaluation_metrics.csv"
COMPARISON_PATH = ROOT / "results" / "model_comparison.csv"
IMPORTANCE_PATH = ROOT / "results" / "feature_importance.csv"

st.set_page_config(
    page_title="StudentWell | Stress Analytics",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

@st.cache_resource
def load_bundle():
    if not MODEL_PATH.exists():
        raise FileNotFoundError("Trained model not found. Run `python -m src.train_model`.")
    bundle = joblib.load(MODEL_PATH)
    expected_sklearn = bundle.get("sklearn_version")
    expected_joblib = bundle.get("joblib_version")
    expected_python = bundle.get("python_version")
    if expected_sklearn and expected_sklearn != sklearn.__version__:
        raise RuntimeError(
            f"Model was trained with scikit-learn {expected_sklearn}, but this environment "
            f"has {sklearn.__version__}. Install the versions in requirements.txt and restart."
        )
    if expected_joblib and expected_joblib != joblib.__version__:
        raise RuntimeError(
            f"Model was packaged with Joblib {expected_joblib}, but this environment "
            f"has {joblib.__version__}. Install the versions in requirements.txt and restart."
        )
    if expected_python and expected_python.split(".")[:2] != platform.python_version().split(".")[:2]:
        raise RuntimeError(
            f"Model was trained on Python {expected_python}; this environment uses "
            f"{platform.python_version()}. Use the Python version specified in .python-version."
        )
    return bundle

@st.cache_data
def load_dataset():
    if not DATASET_PATH.exists():
        raise FileNotFoundError("Dataset not found in dataset/student_lifestyle_dataset.csv.")
    return pd.read_csv(DATASET_PATH)

def inject_styles():
    st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');
    html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
    .stApp { background: #f5f7fc; color: #18233b; }
    [data-testid="stHeader"] { background: rgba(245,247,252,.88); }
    [data-testid="stSidebar"] { background: linear-gradient(180deg,#172554 0%,#29265f 100%); }
    [data-testid="stSidebar"] * { color: #eef2ff !important; }
    [data-testid="stSidebar"] [data-testid="stRadio"] label { padding: .45rem .2rem; }
    h1,h2,h3 { font-family: 'Manrope',sans-serif !important; color:#18233b; }
    .hero { padding: 2rem 2.2rem; border-radius: 24px; color: white;
       background: linear-gradient(115deg,#253b80 0%,#6556b8 58%,#8a7bd2 100%);
       box-shadow: 0 14px 36px rgba(54,62,132,.18); margin: .4rem 0 1.5rem; }
    .hero h1 { color:white !important; font-size:2.25rem; margin:0 0 .5rem; }
    .hero p { color:#e8eaff; font-size:1rem; max-width:720px; margin:0; }
    .eyebrow { text-transform:uppercase; letter-spacing:.13em; font-size:.72rem; font-weight:700; opacity:.8; }
    .metric-card { background:white; border:1px solid #e8ebf5; border-radius:18px;
       padding:1.15rem 1.25rem; box-shadow:0 5px 20px rgba(31,45,89,.045); min-height:118px; }
    .metric-label { color:#71809d; font-size:.84rem; font-weight:600; }
    .metric-value { color:#1b2850; font-family:'Manrope',sans-serif; font-size:2rem; font-weight:800; margin-top:.25rem; }
    .metric-note { color:#8b96ad; font-size:.75rem; }
    .panel { background:white; border:1px solid #e8ebf5; border-radius:18px; padding:1.25rem 1.35rem; }
    .small-muted { color:#74819b; font-size:.88rem; }
    .pill { display:inline-block; border-radius:999px; padding:.35rem .8rem; font-weight:700; font-size:.85rem; }
    .pill-low { background:#dcf7ed; color:#087653; }
    .pill-moderate { background:#fff2d9; color:#99600a; }
    .pill-high { background:#ffe4e8; color:#b4233d; }
    div.stButton > button[kind="primary"] { border:0; border-radius:11px; background:linear-gradient(100deg,#4056a6,#7667c8); font-weight:700; }
    div.stButton > button { border-radius:10px; }
    [data-testid="stForm"] { background:white; border:1px solid #e8ebf5; border-radius:18px; padding:1.2rem; }
    footer { visibility:hidden; }
    </style>
    """, unsafe_allow_html=True)

def metric_card(label, value, note=""):
    st.markdown(
        f'<div class="metric-card"><div class="metric-label">{label}</div>'
        f'<div class="metric-value">{value}</div><div class="metric-note">{note}</div></div>',
        unsafe_allow_html=True,
    )

def label_name(label):
    return {"Low": "Low Stress", "Moderate": "Moderate Stress", "High": "High Stress"}.get(str(label), str(label))

def pill(label):
    cls = {"Low":"pill-low", "Moderate":"pill-moderate", "High":"pill-high"}.get(label, "pill-moderate")
    return f'<span class="pill {cls}">{label_name(label)}</span>'

def make_report(record):
    lines = [
        "STUDENT STRESS LEVEL PREDICTION REPORT",
        "=" * 42,
        f"Prediction ID: {record['id']}",
        f"Date and time: {record['timestamp']}",
        f"Predicted category: {label_name(record['prediction'])}",
        f"Model: {record['model_name']}",
        f"Model confidence: {record['confidence']:.1%}" if record.get("confidence") is not None else "Model confidence: Not available",
        "",
        "INPUT SUMMARY",
    ]
    lines.extend(f"{k.replace('_',' ')}: {v}" for k, v in record["inputs"].items())
    lines += ["", "GENERAL WELL-BEING SUGGESTIONS"]
    lines.extend(f"- {item}" for item in record["recommendations"])
    lines += ["", "Educational estimate only; not a medical or psychological diagnosis."]
    return "\n".join(lines)

inject_styles()

# Persistent academic-use disclaimer visible on every page.
st.info(
    "Academic demonstration only: predictions are dataset-based estimates, "
    "not a medical or psychological diagnosis, screening result, or substitute "
    "for professional support. Do not use this application to make health decisions.",
    icon="ℹ️",
)

try:
    bundle = load_bundle()
    model = bundle["model"]
    feature_names = bundle["feature_names"]
    model_name = bundle.get("model_name", type(model).__name__)
    class_names = bundle.get("class_names", list(getattr(model, "classes_", [])))
    data = load_dataset()
    feature_ranges = dataset_feature_ranges(DATASET_PATH)
except Exception as exc:
    st.error(f"Unable to initialize the application: {exc}")
    st.stop()

if "history" not in st.session_state:
    st.session_state.history = []
if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())

session_id = st.session_state.session_id
db_connected, db_message = database_status()

def current_history():
    """Read this app session's persistent history when MongoDB is available."""
    persisted = get_predictions(session_id)
    if persisted is not None:
        combined = list(reversed(persisted))  # chronological order for existing UI
        persisted_times = {r.get("created_at") for r in combined}
        # Preserve records from this session if an individual MongoDB insert failed.
        for local_record in st.session_state.history:
            if local_record.get("created_at") not in persisted_times:
                combined.append(local_record)
        return sorted(combined, key=lambda r: r.get("created_at", ""))
    return st.session_state.history

# Sidebar navigation
with st.sidebar:
    st.markdown("## 🎓 StudentWell")
    st.caption("AI-powered student wellness insights")
    st.markdown("---")
    page = st.radio(
        "WORKSPACE",
        ["Overview", "New Prediction", "Prediction History", "About Project", "How It Works", "Dataset & Model"],
        label_visibility="visible",
    )
    st.markdown("---")
    st.caption("M.Tech academic project")
    if db_connected:
        st.success("MongoDB history enabled", icon="🗄️")
    else:
        st.warning("Session-only history", icon="ℹ️")
    st.caption("Educational use only • Not a diagnostic tool")

# ---------------------------------------------------------
# Overview dashboard
# ---------------------------------------------------------
if page == "Overview":
    st.markdown("""
    <div class="hero">
      <div class="eyebrow">STUDENT WELLNESS ANALYTICS</div>
      <h1>Understand your study-life balance.</h1>
      <p>Explore an ML-based estimate of student stress patterns using academic and lifestyle indicators.
      Make informed, supportive choices with clear and accessible insights.</p>
    </div>
    """, unsafe_allow_html=True)

    history = current_history()
    total = len(history)
    counts = {k: sum(1 for r in history if r["prediction"] == k) for k in ["Low","Moderate","High"]}
    c1,c2,c3,c4 = st.columns(4)
    with c1: metric_card("Total predictions", total, "This browser session")
    with c2: metric_card("Low Stress", counts["Low"], "Session predictions")
    with c3: metric_card("Moderate Stress", counts["Moderate"], "Session predictions")
    with c4: metric_card("High Stress", counts["High"], "Session predictions")

    left,right = st.columns([1.15, .85], gap="large")
    with left:
        st.markdown("### Stress distribution")
        if total:
            dist = pd.DataFrame({"Stress category":["Low Stress","Moderate Stress","High Stress"],
                                 "Predictions":[counts["Low"],counts["Moderate"],counts["High"]]})
            chart = alt.Chart(dist).mark_bar(cornerRadiusTopLeft=7, cornerRadiusTopRight=7).encode(
                x=alt.X("Stress category:N", sort=["Low Stress","Moderate Stress","High Stress"], title=None),
                y=alt.Y("Predictions:Q", title="Number of predictions"),
                color=alt.Color("Stress category:N", scale=alt.Scale(domain=["Low Stress","Moderate Stress","High Stress"], range=["#35b995","#e8ae4b","#e4778a"]), legend=None),
                tooltip=["Stress category","Predictions"]
            ).properties(height=270)
            st.altair_chart(chart, use_container_width=True)
        else:
            st.info("Your prediction distribution will appear here after you make your first prediction.")
    with right:
        st.markdown("### Wellness snapshot")
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.markdown("**Small, consistent habits matter.**")
        st.write("• Keep a regular sleep and study routine.")
        st.write("• Break large academic tasks into smaller steps.")
        st.write("• Make time for movement and social connection.")
        st.write("• Reach out to a trusted person when you feel overwhelmed.")
        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("### Recent predictions")
    if history:
        recent = pd.DataFrame([{"Date & time":r["timestamp"],"Result":label_name(r["prediction"]),
                                "Model":r["model_name"],"Confidence":f"{r['confidence']:.1%}" if r.get("confidence") is not None else "—"}
                               for r in history[-5:][::-1]])
        st.dataframe(recent, use_container_width=True, hide_index=True)
    else:
        st.caption("No predictions in this session yet. Start with **New Prediction**.")

    st.markdown("### Dataset stress distribution")
    dataset_counts = data["Stress_Level"].value_counts().reindex(["Low", "Moderate", "High"], fill_value=0).rename_axis("Category").reset_index(name="Records")
    dataset_chart = alt.Chart(dataset_counts).mark_arc(innerRadius=58, outerRadius=105).encode(
        theta=alt.Theta("Records:Q"),
        color=alt.Color("Category:N", scale=alt.Scale(domain=["Low", "Moderate", "High"], range=["#35b995", "#e8ae4b", "#e4778a"]), legend=alt.Legend(orient="bottom")),
        tooltip=["Category", "Records"]
    ).properties(height=260)
    st.altair_chart(dataset_chart, use_container_width=True)

    st.markdown("### Dataset at a glance")
    d1,d2,d3 = st.columns(3)
    with d1: metric_card("Dataset records", f"{len(data):,}", "Rows in supplied CSV")
    with d2: metric_card("Input indicators", len(feature_names), "Features used by saved model")
    with d3: metric_card("Stress categories", data["Stress_Level"].nunique(), "Labels in training dataset")

# ---------------------------------------------------------
# Prediction form
# ---------------------------------------------------------
elif page == "New Prediction":
    st.title("Student stress assessment")
    st.markdown("Enter the six academic and lifestyle indicators used by the supplied dataset and trained model.")
    st.info("Academic demonstration only. The permitted ranges below are the observed minimum and maximum values in this dataset; they are not universal lifestyle or health recommendations.")
    st.caption("The five daily time fields must total 24 hours, matching the records in the supplied dataset. Values outside the observed dataset ranges are blocked to avoid unsupported extrapolation.")
    with st.form("prediction_form"):
        st.markdown("#### Academic routine")
        a,b,c = st.columns(3)
        with a:
            study = st.number_input("Study hours per day", min_value=float(feature_ranges['Study_Hours_Per_Day'][0]), max_value=float(feature_ranges['Study_Hours_Per_Day'][1]), value=7.0, step=0.1, help="Allowed range is based on the supplied project dataset.")
        with b:
            extra = st.number_input("Extracurricular hours per day", min_value=float(feature_ranges['Extracurricular_Hours_Per_Day'][0]), max_value=float(feature_ranges['Extracurricular_Hours_Per_Day'][1]), value=2.0, step=0.1, help="Allowed range is based on the supplied project dataset.")
        with c:
            gpa = st.number_input("GPA", min_value=float(feature_ranges['GPA'][0]), max_value=float(feature_ranges['GPA'][1]), value=3.0, step=0.01, help="Allowed range is based on the supplied project dataset.")
        st.markdown("#### Lifestyle balance")
        d,e,f = st.columns(3)
        with d:
            sleep = st.number_input("Sleep hours per day", min_value=float(feature_ranges['Sleep_Hours_Per_Day'][0]), max_value=float(feature_ranges['Sleep_Hours_Per_Day'][1]), value=7.5, step=0.1, help="Allowed range is based on the supplied project dataset.")
        with e:
            social = st.number_input("Social hours per day", min_value=float(feature_ranges['Social_Hours_Per_Day'][0]), max_value=float(feature_ranges['Social_Hours_Per_Day'][1]), value=3.0, step=0.1, help="Allowed range is based on the supplied project dataset.")
        with f:
            activity = st.number_input("Physical activity hours per day", min_value=float(feature_ranges['Physical_Activity_Hours_Per_Day'][0]), max_value=float(feature_ranges['Physical_Activity_Hours_Per_Day'][1]), value=4.5, step=0.1, help="Allowed range is based on the supplied project dataset.")
        submitted = st.form_submit_button("✨ Predict stress level", type="primary", use_container_width=True)

    if submitted:
        values = {
            "Study_Hours_Per_Day": study,
            "Extracurricular_Hours_Per_Day": extra,
            "Sleep_Hours_Per_Day": sleep,
            "Social_Hours_Per_Day": social,
            "Physical_Activity_Hours_Per_Day": activity,
            "GPA": gpa,
        }
        validation_errors = validate_inputs(values, feature_ranges)
        missing = [f for f in feature_names if f not in values]
        if missing:
            st.error(f"Model feature mismatch. Missing required inputs: {missing}")
        elif validation_errors:
            st.warning("Please review the input values before generating a prediction:")
            for message in validation_errors:
                st.write(f"- {message}")
            st.info("No prediction was generated because one or more values are outside the supplied dataset's supported range or daily time total.")
        else:
            input_df = pd.DataFrame([[values[f] for f in feature_names]], columns=feature_names)
            try:
                predicted = str(model.predict(input_df)[0])
                if predicted not in ["Low", "Moderate", "High"]:
                    st.error(f"The saved model returned an unsupported class: {predicted}")
                else:
                    confidence = None
                    if hasattr(model, "predict_proba"):
                        probs = model.predict_proba(input_df)[0]
                        confidence = float(max(probs))
                    now = datetime.now().astimezone()
                    timestamp = now.strftime("%d %b %Y, %I:%M %p %Z")
                    record = {
                        "id": str(uuid.uuid4())[:8],
                        "timestamp": timestamp,
                        "created_at": now.astimezone(timezone.utc).isoformat(),
                        "prediction": predicted,
                        "confidence": confidence,
                        "model_name": model_name,
                        "inputs": values,
                        "recommendations": get_recommendations(predicted),
                    }
                    st.session_state.history.append(record)
                    persisted = save_prediction(record, session_id)
                    record["persisted"] = persisted
                    st.session_state.latest_prediction = record
            except Exception as exc:
                st.error(f"Prediction could not be completed: {exc}")

    record = st.session_state.get("latest_prediction")
    if record:
        st.markdown("---")
        st.markdown("### Prediction result")
        res1,res2 = st.columns([1,1])
        with res1:
            st.markdown('<div class="panel">', unsafe_allow_html=True)
            st.markdown("**Estimated stress category**")
            st.markdown(pill(record["prediction"]), unsafe_allow_html=True)
            st.markdown(f"<div style='font-size:2.1rem;font-weight:800;color:#26366d;margin-top:.7rem'>{label_name(record['prediction'])}</div>", unsafe_allow_html=True)
            if record["confidence"] is not None:
                st.progress(record["confidence"], text=f"Model probability output: {record['confidence']:.1%}")
                st.caption("This probability is not diagnostic certainty or a validated measure of personal stress.")
            st.caption(f"Model: {record['model_name']} • {record['timestamp']}")
            st.markdown("</div>", unsafe_allow_html=True)
        with res2:
            st.markdown("**General well-being suggestions**")
            for suggestion in record["recommendations"]:
                st.write(f"✓ {suggestion}")
        with st.expander("View submitted input summary"):
            st.dataframe(pd.DataFrame([record["inputs"]]).T.rename(columns={0:"Your input"}), use_container_width=True)
        st.download_button("⬇ Download this prediction report", make_report(record),
                           file_name=f"stress_prediction_{record['id']}.txt", mime="text/plain")
        if record.get("persisted"):
            st.success("This prediction was saved to the optional MongoDB history.")
        elif db_connected:
            st.warning("MongoDB is configured, but this record could not be saved. It remains in the current session.")
        st.caption("Public academic demonstration only. This output is a dataset-based educational estimate, not a medical or psychological assessment or diagnosis.")

# ---------------------------------------------------------
# History
# ---------------------------------------------------------
elif page == "Prediction History":
    st.title("Prediction history")
    history = current_history()
    if db_connected:
        st.caption("History is stored in MongoDB and scoped to this active app session. Configure authentication and access controls before using this with multiple real users.")
    else:
        st.caption("MongoDB is not configured, so history is available only in this active Streamlit session.")
    if history:
        table = pd.DataFrame([{
            "Prediction ID":r["id"], "Date & time":r["timestamp"], "Category":label_name(r["prediction"]),
            "Confidence":f"{r['confidence']:.1%}" if r.get("confidence") is not None else "Not available",
            "Model":r["model_name"]
        } for r in history[::-1]])
        st.dataframe(table, use_container_width=True, hide_index=True)
        selected = st.selectbox("Inspect a prediction", [r["id"] for r in history[::-1]], format_func=lambda x:f"Prediction #{x}")
        chosen = next(r for r in history if r["id"] == selected)
        st.markdown("### Prediction details")
        st.markdown(pill(chosen["prediction"]), unsafe_allow_html=True)
        st.write(f"**Date:** {chosen['timestamp']}  \n**Model:** {chosen['model_name']}")
        if chosen["confidence"] is not None:
            st.write(f"**Model confidence:** {chosen['confidence']:.1%}")
        st.write("**Input values**")
        st.dataframe(pd.DataFrame([chosen["inputs"]]).T.rename(columns={0:"Value"}), use_container_width=True)
        st.write("**Suggestions**")
        for item in chosen["recommendations"]:
            st.write(f"• {item}")
        st.download_button("Download selected report", make_report(chosen),
                           file_name=f"stress_prediction_{chosen['id']}.txt", mime="text/plain")
        csv_bytes = pd.DataFrame([{"id":r["id"],"timestamp":r["timestamp"],"prediction":r["prediction"],
                                   "confidence":r["confidence"],"model":r["model_name"],**r["inputs"]} for r in history]).to_csv(index=False).encode("utf-8")
        st.download_button("Download complete history (CSV)", csv_bytes, "prediction_history.csv", "text/csv")
    else:
        st.info("No prediction history is available yet. Complete a prediction to populate this page.")

# ---------------------------------------------------------
# Project information
# ---------------------------------------------------------
elif page == "About Project":
    st.title("About the project")
    st.markdown("""
    <div class="hero"><div class="eyebrow">MACHINE LEARNING • STUDENT WELLNESS</div>
    <h1>Student Stress Level Predictor</h1>
    <p>An academic demonstration that applies supervised classification to student lifestyle indicators
    and presents an estimated stress category in an accessible web interface.</p></div>
    """, unsafe_allow_html=True)
    st.markdown("### Project objectives")
    st.write("- Apply machine learning classification to a student lifestyle dataset.")
    st.write("- Compare Logistic Regression, Decision Tree, and Random Forest classifiers.")
    st.write("- Present a model-generated category with transparent input values.")
    st.write("- Encourage general, non-medical student well-being practices.")
    st.warning("The result is a dataset-based educational estimate, not a validated psychological assessment or medical diagnosis.")

elif page == "How It Works":
    st.title("How it works")
    steps = [
        ("01","Provide indicators","Enter the six academic and lifestyle features expected by the trained model."),
        ("02","Preprocessing pipeline","The saved scikit-learn pipeline applies its stored preprocessing and classifier steps."),
        ("03","Classification","The selected trained model predicts one of the three dataset classes: Low, Moderate, or High."),
        ("04","Understand the result","The interface shows the predicted category, supported model probability output, submitted inputs, and general suggestions."),
    ]
    for num,title,desc in steps:
        st.markdown(f'<div class="panel" style="margin-bottom:.8rem"><span style="color:#7667c8;font-weight:800">{num}</span><h3 style="margin:.2rem 0">{title}</h3><span class="small-muted">{desc}</span></div>', unsafe_allow_html=True)
    st.caption("Predictions are generated by the saved model file; no random or manually fabricated prediction values are used.")

# ---------------------------------------------------------
# Dataset and model transparency
# ---------------------------------------------------------
elif page == "Dataset & Model":
    st.title("Dataset & model information")
    st.markdown("### Dataset profile")
    st.write(f"The supplied CSV contains **{len(data):,} rows** and **{len(data.columns)} columns**.")
    st.write("Columns:", ", ".join(data.columns.tolist()))
    st.dataframe(data.head(8), use_container_width=True, hide_index=True)
    st.markdown("#### Target category distribution")
    target_counts = data["Stress_Level"].value_counts().rename_axis("Stress category").reset_index(name="Records")
    target_chart = alt.Chart(target_counts).mark_bar(cornerRadiusTopRight=7, cornerRadiusBottomRight=7).encode(
        x=alt.X("Records:Q", title="Dataset records"),
        y=alt.Y("Stress category:N", sort="-x", title=None),
        color=alt.Color("Stress category:N", scale=alt.Scale(domain=["Low","Moderate","High"],range=["#35b995","#e8ae4b","#e4778a"]), legend=None),
        tooltip=["Stress category","Records"]
    ).properties(height=190)
    st.altair_chart(target_chart, use_container_width=True)
    st.markdown("### Saved model")
    st.write(f"**Selected estimator:** {model_name}")
    st.write("**Input features expected by model:**")
    for feature in feature_names:
        st.write(f"- `{feature}`")
    st.write("**Classes:**", ", ".join(class_names))
    st.write("**Preprocessing / classifier pipeline:**")
    try:
        for name, step in model.steps:
            st.write(f"- {name}: {type(step).__name__}")
    except Exception:
        st.write(type(model).__name__)
    st.markdown("### Model comparison and evaluation")
    if METRICS_PATH.exists():
        metrics = pd.read_csv(METRICS_PATH)
        st.dataframe(metrics, use_container_width=True, hide_index=True)
        st.caption("This metrics file contains the selected model's recorded evaluation only. It does not contain the full side-by-side results for all three candidate algorithms.")
    else:
        st.info("No saved evaluation metrics file was found.")
    st.markdown("### Cross-validated model comparison")
    if COMPARISON_PATH.exists():
        comparison = pd.read_csv(COMPARISON_PATH)
        st.caption("Five-fold stratified cross-validation is performed on the training partition. Holdout metrics are calculated on a separate test partition and are not used for model selection.")
        display_cols = [c for c in ["Model", "CV_Accuracy_Mean", "CV_Accuracy_Std", "CV_Precision_Macro_Mean", "CV_Recall_Macro_Mean", "CV_F1_Macro_Mean", "CV_F1_Macro_Std", "Holdout_Accuracy", "Holdout_F1_Macro"] if c in comparison.columns]
        st.dataframe(comparison[display_cols].round(4), use_container_width=True, hide_index=True)
        chart_data = comparison.melt(id_vars="Model", value_vars=["CV_Accuracy_Mean", "CV_F1_Macro_Mean"], var_name="Metric", value_name="Score")
        chart = alt.Chart(chart_data).mark_bar().encode(
            x=alt.X("Model:N", title=None), y=alt.Y("Score:Q", scale=alt.Scale(domain=[0, 1]), title="Mean cross-validation score"),
            color="Metric:N", xOffset="Metric:N", tooltip=["Model", "Metric", alt.Tooltip("Score:Q", format=".3f")]
        ).properties(height=280)
        st.altair_chart(chart, use_container_width=True)
    else:
        st.info("Model comparison results are not generated yet. Run `python -m src.model_analysis` from the project folder.")

    if IMPORTANCE_PATH.exists():
        st.markdown("### Saved model feature importance")
        importance = pd.read_csv(IMPORTANCE_PATH)
        importance_chart = alt.Chart(importance).mark_bar(cornerRadiusEnd=5).encode(
            x=alt.X("Importance:Q", title="Relative importance"),
            y=alt.Y("Feature:N", sort="-x", title=None),
            tooltip=["Feature", alt.Tooltip("Importance:Q", format=".3f")]
        ).properties(height=250)
        st.altair_chart(importance_chart, use_container_width=True)
        st.caption("Feature importance is specific to the saved estimator; it is not causal evidence.")

    audit_path = ROOT / "results" / "dataset_audit.json"
    if audit_path.exists():
        import json
        audit = json.loads(audit_path.read_text(encoding="utf-8"))
        st.markdown("### Dataset quality audit")
        st.write(f"Duplicate rows: **{audit['duplicate_rows']}** · Duplicate feature rows (excluding ID/target): **{audit['duplicate_feature_rows_excluding_id_and_target']}**")
        st.write("Student_ID is used only as a record identifier and is excluded from model inputs.")

    cm = ROOT / "results" / "confusion_matrix.png"
    if cm.exists():
        st.image(str(cm), caption="Saved confusion matrix from the existing evaluation run", use_container_width=True)
    st.info("Academic demonstration: evaluation scores describe performance on the supplied project dataset only. They should not be interpreted as evidence of real-world or clinical stress assessment accuracy.")
    st.markdown("### Input range reference")
    range_rows = [{"Feature": name, "Observed minimum": low, "Observed maximum": high} for name, (low, high) in feature_ranges.items()]
    st.dataframe(pd.DataFrame(range_rows), use_container_width=True, hide_index=True)
    st.caption("These ranges are empirical bounds from the supplied CSV, not recommended or medically validated values.")
    st.markdown("### Dataset reference")
    st.write("The project dataset is included in the academic demonstration package. Dataset columns, observed ranges, and class distribution are displayed above for transparency.")
