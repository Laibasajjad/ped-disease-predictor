import html
import warnings
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from pediatric_preprocessing import build_features

APP_DIR = Path(__file__).resolve().parent
MODEL_PATH = APP_DIR / "pediatric_ccp_final_model.joblib"

# Kept in the model, but moved out of the routine pediatric flow (adult-oriented,
# caregiver-oriented or sensitive wording).
OPTIONAL_CONTEXT_CODES = {
    "E_11", "E_27", "E_35", "E_60", "E_61", "E_62", "E_78", "E_79",
    "E_115", "E_141", "E_163", "E_167", "E_189", "E_198", "E_208",
}

STEPS = ["Child", "Symptoms", "Details"]

st.set_page_config(
    page_title="Pediatric Disease Risk Stratification",
    page_icon="🩺",
    layout="wide",
)

# ----------------------------------------------------------------------------
# Styling: light clinical paper, deep teal as the single accent.
# ----------------------------------------------------------------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,500;12..96,700&family=Public+Sans:wght@400;500;600&display=swap');

:root {
  --paper:#F5F6F2; --card:#FFFFFF; --ink:#14211F; --muted:#5E6B68;
  --line:#DCE2DE; --teal:#0B5D5B; --teal-soft:#E1EFEC; --amber:#FFF4D6;
  --amber-line:#E7CF8A; --risk:#B4410C; --risk-soft:#FBE8DC;
}
html, body, .stApp, [data-testid="stAppViewContainer"] {
  background: var(--paper) !important; color: var(--ink);
  font-family: 'Public Sans', sans-serif;
}
[data-testid="stHeader"] {background: transparent;}
.block-container {max-width: 1080px; padding-top: 1.6rem; padding-bottom: 2rem;}
h1,h2,h3,h4 {font-family:'Bricolage Grotesque', sans-serif !important; color: var(--ink) !important; letter-spacing:-.01em;}
p, label, span, li {color: var(--ink);}

.topbar {display:flex; align-items:baseline; justify-content:space-between; margin-bottom:.4rem;}
.brand {font-family:'Bricolage Grotesque'; font-weight:700; font-size:1.45rem; color:var(--ink);}
.brand small {font-family:'Public Sans'; font-weight:500; color:var(--muted); font-size:.82rem; margin-left:.7rem;}

.notice {background:var(--amber); border:1px solid var(--amber-line); border-radius:10px;
  padding:.6rem .9rem; font-size:.84rem; color:#5B4A12; margin:.5rem 0 1.1rem;}

.stepper {display:flex; gap:.5rem; margin:.2rem 0 1.3rem;}
.stepper div {flex:1; padding:.55rem .8rem; border-radius:10px; border:1px solid var(--line);
  background:var(--card); color:var(--muted); font-size:.9rem; font-weight:500;}
.stepper div.on {background:var(--teal); border-color:var(--teal); color:#fff;}
.stepper div.done {background:var(--teal-soft); border-color:#B7D6D0; color:var(--teal);}

.card {background:var(--card); border:1px solid var(--line); border-radius:14px; padding:1.3rem 1.4rem;}
.card h3 {margin-top:0;}
.lead {color:var(--muted); font-size:.95rem; margin:-.3rem 0 1rem;}

.sumhead {font-family:'Bricolage Grotesque'; font-weight:700; font-size:1.02rem; margin-bottom:.5rem;}
.sumrow {color:var(--muted); font-size:.85rem; margin:.7rem 0 .3rem;}
.chip {display:inline-block; background:var(--teal-soft); color:var(--teal); border-radius:999px;
  padding:.18rem .65rem; font-size:.8rem; margin:0 .3rem .3rem 0;}
.empty {color:var(--muted); font-size:.88rem; font-style:italic;}

.result-main {background:var(--card); border:1px solid var(--line); border-radius:16px; padding:1.6rem 1.8rem;}
.result-kicker {color:var(--muted); font-size:.88rem;}
.result-name {font-family:'Bricolage Grotesque'; font-weight:700; font-size:2.1rem; line-height:1.15; margin:.2rem 0 .8rem;}
.badge {display:inline-block; border-radius:8px; padding:.28rem .7rem; font-size:.85rem; font-weight:600;}
.badge.high {background:var(--risk-soft); color:var(--risk);}
.badge.norm {background:var(--teal-soft); color:var(--teal);}
.bar-row {margin:.85rem 0;}
.bar-top {display:flex; justify-content:space-between; font-size:.95rem; margin-bottom:.3rem;}
.bar-track {height:9px; background:#E7ECE9; border-radius:99px; overflow:hidden;}
.bar-fill {height:100%; background:var(--teal); border-radius:99px;}
.bar-fill.first {background:var(--teal);} .bar-fill.rest {background:#7FB3AD;}

/* Secondary buttons (Back, Edit answers): white with a teal outline */
.stButton>button,
.stButton>button[kind="secondary"],
button[data-testid="stBaseButton-secondary"] {
  border-radius:10px; font-weight:600; background:#FFFFFF !important;
  border:1.5px solid var(--teal) !important; color:var(--teal) !important;
}
.stButton>button p, button[data-testid="stBaseButton-secondary"] p {color:var(--teal) !important;}
.stButton>button:hover,
button[data-testid="stBaseButton-secondary"]:hover {
  background:var(--teal-soft) !important; border-color:var(--teal) !important; color:var(--teal) !important;
}
/* Primary buttons: solid teal with white text */
.stButton>button[kind="primary"],
button[data-testid="stBaseButton-primary"] {
  background:var(--teal) !important; border:1.5px solid var(--teal) !important; color:#FFFFFF !important;
}
.stButton>button[kind="primary"] p, button[data-testid="stBaseButton-primary"] p {color:#FFFFFF !important;}
.stButton>button[kind="primary"]:hover,
button[data-testid="stBaseButton-primary"]:hover {
  background:#094846 !important; border-color:#094846 !important; color:#FFFFFF !important;
}
div[data-baseweb="select"] > div {border-radius:10px;}
</style>
""", unsafe_allow_html=True)


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------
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
        out.append((str(value), meaning.get("en") or str(value)))
    return out


def init_state():
    st.session_state.setdefault("step", 0)
    st.session_state.setdefault("age", 5.0)
    st.session_state.setdefault("sex", "Female")
    st.session_state.setdefault("sym", [])
    st.session_state.setdefault("hist", [])
    st.session_state.setdefault("ctx", [])
    st.session_state.setdefault("extra", [])
    # Widgets on other steps are not rendered, and Streamlit would drop their
    # values. Re-assigning each key keeps answers when moving between steps.
    for k in list(st.session_state.keys()):
        if k.split("_")[0] in {"age", "sex", "sym", "hist", "ctx", "extra", "ans"}:
            st.session_state[k] = st.session_state[k]


def go(step):
    st.session_state.step = step


def reset():
    for k in list(st.session_state.keys()):
        del st.session_state[k]


def build_catalog(artifact, meta):
    """Group every model question by how it should be asked."""
    binary = list(artifact["binary_feature_codes"])
    routine = [c for c in binary if c not in OPTIONAL_CONTEXT_CODES]
    context = [c for c in binary if c in OPTIONAL_CONTEXT_CODES]
    symptoms = [c for c in routine if not meta.get(c, {}).get("is-antecedent")]
    history = [c for c in routine if meta.get(c, {}).get("is-antecedent")]

    kinds = {}
    for code in artifact["multi_codes"]:
        kinds[code] = "multi"
    for code in artifact["ordinal_codes"]:
        kinds[code] = "ordinal"
    for code in artifact["nominal_codes"]:
        kinds[code] = "nominal"
    for code in artifact["binary_categorical_codes"]:
        kinds[code] = "bincat"
    return symptoms, history, context, kinds


def collect_tokens(meta, kinds):
    ss = st.session_state
    tokens = list(ss["sym"]) + list(ss["hist"]) + list(ss["ctx"])
    for code in ss["extra"]:
        answer = ss.get(f"ans_{code}")
        if answer is None:
            continue
        if kinds[code] == "ordinal":
            tokens.append(f"{code}_@_{answer}")
        else:
            mapping = {d: v for v, d in value_options(meta.get(code, {}))}
            tokens.append(f"{code}_@_{mapping[answer]}")
    return tokens


def chips(items):
    if not items:
        return '<div class="empty">Nothing selected yet</div>'
    return "".join(f'<span class="chip">{html.escape(i)}</span>' for i in items)


def summary_panel(meta, kinds):
    ss = st.session_state
    sym = [label(meta.get(c, {})) for c in ss["sym"]]
    hist = [label(meta.get(c, {})) for c in ss["hist"] + ss["ctx"]]
    details = [
        label(meta.get(c, {})) for c in ss["extra"] if ss.get(f"ans_{c}") is not None
    ]
    st.markdown(
        f"""<div class="card">
        <div class="sumhead">Case so far</div>
        <div class="sumrow">{ss['age']:g} years · {ss['sex']}</div>
        <div class="sumrow">Symptoms</div>{chips(sym)}
        <div class="sumrow">History and risk factors</div>{chips(hist)}
        <div class="sumrow">Details</div>{chips(details)}
        </div>""",
        unsafe_allow_html=True,
    )


def nav(back=None, next_label=None, next_to=None, primary_label=None):
    cols = st.columns([1, 3, 1.4])
    with cols[0]:
        if back is not None:
            st.button("Back", on_click=go, args=(back,), use_container_width=True)
    with cols[2]:
        if next_to is not None:
            st.button(next_label, on_click=go, args=(next_to,), type="primary",
                      use_container_width=True)


# ----------------------------------------------------------------------------
# Steps
# ----------------------------------------------------------------------------
def step_child():
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown("### About the child")
    st.markdown('<div class="lead">Two quick details to start. Everything else is optional.</div>',
                unsafe_allow_html=True)
    c1, c2 = st.columns([3, 2])
    with c1:
        st.slider("Age (years)", 0.0, 12.0, step=0.5, key="age")
    with c2:
        st.radio("Sex", ["Female", "Male"], horizontal=True, key="sex")
    st.markdown("</div>", unsafe_allow_html=True)
    st.write("")
    nav(next_label="Continue to symptoms", next_to=1)


def step_symptoms(meta, symptoms, history, context, kinds):
    left, right = st.columns([3, 2], gap="large")
    with left:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown("### What is going on?")
        st.markdown('<div class="lead">Type to search, then pick everything that applies. '
                    'Anything you skip is treated as not present.</div>', unsafe_allow_html=True)
        fmt = lambda c: label(meta.get(c, {}))
        st.multiselect(f"Symptoms ({len(symptoms)} available)", symptoms, key="sym",
                       format_func=fmt, placeholder="Search symptoms, e.g. fever, cough, rash")
        if history:
            st.multiselect(f"History and risk factors ({len(history)} available)", history,
                           key="hist", format_func=fmt,
                           placeholder="Search history, e.g. asthma, smoke exposure")
        if context:
            with st.expander("More context (sensitive or age-specific)"):
                st.caption("Not part of the routine pediatric flow. Use only in a reviewed synthetic test case.")
                st.multiselect("Additional context", context, key="ctx", format_func=fmt,
                               placeholder="Search additional context")
        st.markdown("</div>", unsafe_allow_html=True)
    with right:
        summary_panel(meta, kinds)
    st.write("")
    nav(back=0, next_label="Continue to details", next_to=2)


def render_detail(code, meta, kinds):
    m = meta.get(code, {})
    kind = kinds[code]
    key = f"ans_{code}"
    if kind == "ordinal":
        st.selectbox(label(m), list(range(0, 11)), index=None, key=key,
                     placeholder="Choose 0 to 10")
    else:
        opts = [d for _, d in value_options(m)]
        st.selectbox(label(m), opts, index=None, key=key, placeholder="Choose an answer")


def step_details(meta, symptoms, history, context, kinds):
    left, right = st.columns([3, 2], gap="large")
    with left:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown("### Anything more specific?")
        st.markdown('<div class="lead">Optional follow-ups such as pain location, intensity or '
                    'duration. Add only the ones you know.</div>', unsafe_allow_html=True)
        codes = list(kinds.keys())
        st.multiselect(f"Add a detail ({len(codes)} available)", codes, key="extra",
                       format_func=lambda c: label(meta.get(c, {})),
                       placeholder="Search follow-up questions")
        for code in st.session_state["extra"]:
            render_detail(code, meta, kinds)
        st.markdown("</div>", unsafe_allow_html=True)
    with right:
        summary_panel(meta, kinds)
    st.write("")
    cols = st.columns([1, 3, 1.4])
    with cols[0]:
        st.button("Back", on_click=go, args=(1,), use_container_width=True)
    with cols[2]:
        st.button("Run prediction", on_click=go, args=(3,), type="primary",
                  use_container_width=True)


def predict(artifact, meta, kinds):
    tokens = collect_tokens(meta, kinds)
    frame = pd.DataFrame([{
        "AGE": float(st.session_state["age"]),
        "SEX": "F" if st.session_state["sex"] == "Female" else "M",
        "EVIDENCES": str(tokens),
    }])
    X, unmapped = build_features(frame, artifact["schema"], return_unmapped=True)
    if unmapped:
        raise ValueError(f"Unmapped evidence tokens: {unmapped}")
    if artifact.get("selected_preprocessing_strategy", "").startswith("B:"):
        for code, median_value in artifact.get("ordinal_medians", {}).items():
            X.loc[X[code] < 0, code] = median_value
    probabilities = artifact["model"].predict_proba(X)[0]
    order = probabilities.argsort()[::-1][:3]
    return tokens, probabilities, order


def step_result(artifact, meta, kinds):
    try:
        tokens, probs, order = predict(artifact, meta, kinds)
    except Exception as exc:
        st.error(f"Prediction failed: {exc}")
        st.button("Back to details", on_click=go, args=(2,))
        return

    top = int(order[0])
    disease = artifact["class_names"][top]
    high = disease in artifact["high_risk_diseases"]
    badge = ('<span class="badge high">High-risk group</span>' if high
             else '<span class="badge norm">Not in the defined high-risk group</span>')

    left, right = st.columns([3, 2], gap="large")
    with left:
        st.markdown(
            f"""<div class="result-main">
            <div class="result-kicker">Most likely model output</div>
            <div class="result-name">{html.escape(disease)}</div>
            {badge}
            <div class="result-kicker" style="margin-top:1rem;">
              Model score {float(probs[top]):.1%} · {len(tokens)} evidence entries used
            </div></div>""",
            unsafe_allow_html=True,
        )
        st.write("")
        rows = ""
        for rank, idx in enumerate(order):
            name = html.escape(artifact["class_names"][int(idx)])
            p = float(probs[int(idx)])
            cls = "first" if rank == 0 else "rest"
            rows += (f'<div class="bar-row"><div class="bar-top"><span>{name}</span>'
                     f'<b>{p:.1%}</b></div><div class="bar-track">'
                     f'<div class="bar-fill {cls}" style="width:{max(p*100, 1):.1f}%"></div></div></div>')
        st.markdown(f'<div class="card"><div class="sumhead">Top 3 model outputs</div>{rows}</div>',
                    unsafe_allow_html=True)
        st.caption("Scores are uncalibrated random-forest vote shares, not clinical probabilities. "
                   "This is a synthetic-data classification only.")
    with right:
        summary_panel(meta, kinds)
        st.write("")
        st.button("Edit answers", on_click=go, args=(2,), use_container_width=True)
        st.button("Start a new case", on_click=reset, type="primary", use_container_width=True)


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main():
    if not MODEL_PATH.exists():
        st.error("Model file not found. Keep app.py beside pediatric_ccp_final_model.joblib.")
        st.stop()

    artifact = load_artifact()
    meta = artifact["evidence_metadata"]
    symptoms, history, context, kinds = build_catalog(artifact, meta)
    init_state()
    step = st.session_state.step

    st.markdown(
        f"""<div class="topbar"><div class="brand">Pediatric Disease Risk Stratification
        <small>Random Forest · {len(artifact['class_names'])} diseases · synthetic DDXPlus data</small></div></div>
        <div class="notice"><b>Research use only.</b> Academic demonstration on synthetic data. Not a medical
        device, diagnosis or triage tool. Do not enter real patient information.</div>""",
        unsafe_allow_html=True,
    )

    labels = STEPS + ["Result"]
    stepper = "".join(
        f'<div class="{"on" if i == step else "done" if i < step else ""}">{i + 1}. {name}</div>'
        for i, name in enumerate(labels)
    )
    st.markdown(f'<div class="stepper">{stepper}</div>', unsafe_allow_html=True)

    if step == 0:
        step_child()
    elif step == 1:
        step_symptoms(meta, symptoms, history, context, kinds)
    elif step == 2:
        step_details(meta, symptoms, history, context, kinds)
    else:
        step_result(artifact, meta, kinds)

    st.write("")
    st.caption("Not clinically validated. Must not be used for diagnosis or triage.")


if __name__ == "__main__":
    main()