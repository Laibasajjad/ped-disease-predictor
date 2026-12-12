import warnings
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from pediatric_preprocessing import build_features

APP_DIR = Path(__file__).resolve().parent
MODEL_PATH = APP_DIR / "pediatric_ccp_final_model.joblib"

# These are not deleted from the model. They are moved out of the routine
# pediatric evidence form because the wording is adult-oriented, caregiver-
# oriented, or sensitive for a general 0–12 demonstration interface.
OPTIONAL_CONTEXT_CODES = {
    "E_11",   # breastfeeding one of your children (caregiver wording)
    "E_27",   # sexually transmitted infection history (sensitive history)
    "E_35",   # regular coffee/tea consumption
    "E_60",   # regular energy-drink consumption
    "E_61",   # intravenous drug use
    "E_62",   # regular stimulant-drug use
    "E_78",   # excessive alcohol use/addiction
    "E_79",   # cigarette smoking
    "E_115",  # unprotected sex with multiple partners
    "E_141",  # menarche before age 12 (puberty-specific/sensitive)
    "E_163",  # vaginal discharge (sensitive symptom)
    "E_167",  # current pregnancy
    "E_189",  # sexual contact with an HIV-positive partner
    "E_198",  # working in agriculture (adult-oriented wording)
    "E_208",  # adult BMI <18.5 threshold; not an age-adjusted pediatric BMI measure
}

st.set_page_config(
    page_title="Pediatric Disease Risk Stratification",
    page_icon="🧬",
    layout="wide",
)

st.markdown("""
<style>
.stApp {
    background: radial-gradient(circle at 12% 0%, #172d50 0%, #0b1425 42%, #070d18 100%);
    color: #e8eef8;
}
.block-container {max-width: 1220px; padding-top: 2rem; padding-bottom: 3rem;}
.hero {
    padding: 2rem 2.2rem; border: 1px solid #29466d; border-radius: 22px;
    background: linear-gradient(120deg, rgba(24,53,91,.96), rgba(12,25,45,.96));
    margin-bottom: 1.2rem;
}
.notice {
    border: 1px solid #806a35; background: rgba(95,71,20,.18);
    border-radius: 14px; padding: 1rem 1.2rem; color: #f6df9d;
    margin: 1rem 0;
}
.panel {
    background: rgba(13,25,44,.78); border: 1px solid #253955;
    border-radius: 18px; padding: 1.2rem 1.3rem; margin: .8rem 0;
}
.metric {
    background: linear-gradient(145deg, #142a48, #101d32);
    border: 1px solid #29466d; border-radius: 16px; padding: 1rem;
    min-height: 118px;
}
.metric-label {color:#9db2cf; font-size:.82rem; margin-bottom:.45rem;}
.metric-value {font-size:1.35rem; font-weight:700; color:#f3f7ff;}
.small-muted {color:#9aabc3; font-size:.86rem;}
div[data-testid="stExpander"] {
    border: 1px solid #263c5a; border-radius: 13px; background: rgba(13,25,44,.5);
}
.stButton>button[kind="primary"] {
    border-radius: 12px; border: 1px solid #3b82f6;
    background: linear-gradient(90deg,#2563eb,#0ea5e9); font-weight:700;
}
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_artifact():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return joblib.load(MODEL_PATH)

def label(meta):
    return meta.get("question_en") or meta.get("name") or "Evidence"

def value_options(meta):
    values = meta.get("possible-values") or list((meta.get("value_meaning") or {}).keys())
    meanings = meta.get("value_meaning") or {}
    out = []
    for value in values:
        meaning = meanings.get(str(value), {})
        display = meaning.get("en") or str(value)
        out.append((str(value), display))
    return out

def main():
    if not MODEL_PATH.exists():
        st.error("Model file not found. Keep app.py beside pediatric_ccp_final_model.joblib.")
        st.stop()

    artifact = load_artifact()
    meta = artifact["evidence_metadata"]
    schema = artifact["schema"]

    st.markdown("""
    <div class="hero">
      <div style="letter-spacing:.18em;color:#7dd3fc;font-size:.76rem;font-weight:700;">AI · ACADEMIC PROTOTYPE</div>
      <h1 style="margin:.65rem 0;color:#f8fbff;">🧬 Pediatric Disease Risk Stratification</h1>
      <p style="color:#bdcbe0;margin:0;">Synthetic DDXPlus dataset · Random Forest · 42 disease classes</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="notice"><b>Research-use notice:</b> This is an academic demonstration using synthetic data.
    It is not a medical device, diagnosis, triage service, or substitute for a qualified healthcare professional.
    Do not enter real patient information or use the output to make healthcare decisions.</div>
    """, unsafe_allow_html=True)

    st.caption(f"Loaded model: Random Forest · {len(artifact['class_names'])} disease classes · {len(artifact['feature_names'])} model features")
    st.markdown('<div class="panel">', unsafe_allow_html=True)
    st.subheader("1. Demographic information")
    c1, c2 = st.columns(2)
    with c1:
        age = st.number_input("Age (years)", min_value=0.0, max_value=12.0, value=5.0, step=0.5)
    with c2:
        sex_label = st.selectbox("Sex", ["Female", "Male"])
    sex = "F" if sex_label == "Female" else "M"
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="panel">', unsafe_allow_html=True)
    st.subheader("2. Symptoms and evidence")
    st.caption("Only evidence fields supported by the saved model are shown. Leave an item as Not provided if information is unavailable.")
    st.info("For Yes/No evidence, select Yes only when the evidence is present. In this model, No and Not provided both remain inactive for binary evidence.")

    binary_codes = list(artifact["binary_feature_codes"])
    routine_codes = [c for c in binary_codes if c not in OPTIONAL_CONTEXT_CODES]
    optional_codes = [c for c in binary_codes if c in OPTIONAL_CONTEXT_CODES]

    selected_tokens = []

    def render_binary(codes, prefix):
        cols = st.columns(2)
        for i, code in enumerate(codes):
            question = label(meta.get(code, {}))
            with cols[i % 2]:
                answer = st.selectbox(
                    question,
                    ["Not provided", "Yes", "No"],
                    index=0,
                    key=f"{prefix}_{code}",
                )
            if answer == "Yes":
                selected_tokens.append(code)

    with st.expander(f"Routine pediatric evidence ({len(routine_codes)} questions)", expanded=True):
        render_binary(routine_codes, "routine")

    with st.expander(f"Additional / sensitive / age-specific context ({len(optional_codes)} questions)", expanded=False):
        st.caption("These fields are retained in the model schema but are not part of the routine pediatric-facing form. Only use them in an appropriately reviewed synthetic test case.")
        render_binary(optional_codes, "optional")

    multi_codes = list(artifact["multi_codes"])
    with st.expander(f"Multiple-choice evidence ({len(multi_codes)} questions)", expanded=True):
        for code in multi_codes:
            m = meta.get(code, {})
            opts = value_options(m)
            display_to_value = {display: value for value, display in opts}
            labels = ["Not provided"] + [display for _, display in opts]
            choice = st.selectbox(label(m), labels, key=f"multi_{code}")
            if choice != "Not provided":
                selected_tokens.append(f"{code}_@_{display_to_value[choice]}")

    ordinal_codes = list(artifact["ordinal_codes"])
    with st.expander(f"Numeric evidence ({len(ordinal_codes)} questions)", expanded=True):
        st.caption("Values use the dataset's 0–10 scale. The interface does not assign additional clinical meaning.")
        for code in ordinal_codes:
            m = meta.get(code, {})
            choice = st.selectbox(label(m), ["Not provided"] + list(range(0, 11)), key=f"ordinal_{code}")
            if choice != "Not provided":
                selected_tokens.append(f"{code}_@_{choice}")

    nominal_codes = list(artifact["nominal_codes"])
    with st.expander(f"Categorical evidence ({len(nominal_codes)} questions)", expanded=True):
        for code in nominal_codes:
            m = meta.get(code, {})
            opts = value_options(m)
            display_to_value = {display: value for value, display in opts}
            choice = st.selectbox(label(m), ["Not provided"] + [d for _, d in opts], key=f"nominal_{code}")
            if choice != "Not provided":
                selected_tokens.append(f"{code}_@_{display_to_value[choice]}")

    bincat_codes = list(artifact["binary_categorical_codes"])
    with st.expander(f"Yes/No categorical evidence ({len(bincat_codes)} questions)", expanded=True):
        for code in bincat_codes:
            m = meta.get(code, {})
            opts = value_options(m)
            display_to_value = {display: value for value, display in opts}
            choice = st.selectbox(label(m), ["Not provided"] + [d for _, d in opts], key=f"bincat_{code}")
            if choice != "Not provided":
                selected_tokens.append(f"{code}_@_{display_to_value[choice]}")
    st.markdown('</div>', unsafe_allow_html=True)

    st.caption(f"Evidence entries marked present/selected: {len(selected_tokens)}")

    if st.button("Run model prediction", type="primary", use_container_width=True):
        try:
            frame = pd.DataFrame([{
                "AGE": float(age),
                "SEX": sex,
                "EVIDENCES": str(selected_tokens),
            }])
            X, unmapped = build_features(frame, schema, return_unmapped=True)
            if unmapped:
                st.error(f"Preprocessing found unmapped evidence tokens: {unmapped}")
                st.stop()

            if artifact.get("selected_preprocessing_strategy", "").startswith("B:"):
                for code, median_value in artifact.get("ordinal_medians", {}).items():
                    X.loc[X[code] < 0, code] = median_value

            model = artifact["model"]
            probabilities = model.predict_proba(X)[0]
            order = probabilities.argsort()[::-1][:3]
            predicted_index = int(order[0])
            disease = artifact["class_names"][predicted_index]
            risk_group = "HIGH-RISK" if disease in artifact["high_risk_diseases"] else "NOT IN DEFINED HIGH-RISK GROUP"
            score = float(probabilities[predicted_index])

            st.markdown("### 3. Model output")
            a, b, c = st.columns(3)
            with a:
                st.markdown(f'<div class="metric"><div class="metric-label">Predicted disease</div><div class="metric-value">{disease}</div></div>', unsafe_allow_html=True)
            with b:
                st.markdown(f'<div class="metric"><div class="metric-label">Assignment-defined group</div><div class="metric-value">{risk_group}</div></div>', unsafe_allow_html=True)
            with c:
                st.markdown(f'<div class="metric"><div class="metric-label">Uncalibrated model score</div><div class="metric-value">{score:.1%}</div></div>', unsafe_allow_html=True)

            st.markdown("#### Top 3 model outputs")
            for idx in order:
                name = artifact["class_names"][int(idx)]
                prob = float(probabilities[int(idx)])
                st.write(f"**{name}** — {prob:.2%}")
                st.progress(prob)

            st.caption("Scores are uncalibrated model vote shares, not clinical probabilities. The result is a synthetic-data model classification only.")
        except Exception as exc:
            st.error(f"Prediction failed: {exc}")

    with st.expander("About this prototype"):
        st.write(
            "The saved Random Forest model was trained on the pediatric subset of the synthetic DDXPlus dataset. "
            "The interface reuses the saved preprocessing module and the original 907-feature model schema. "
            "Some adult-oriented, caregiver-oriented, or sensitive questions are moved into an optional section; "
            "their model features remain in the schema and are simply left inactive unless explicitly selected."
        )
        st.write("This prototype has not been clinically validated and must not be used for diagnosis or triage.")

if __name__ == "__main__":
    main()
