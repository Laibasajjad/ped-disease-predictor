"""Inference helpers. Import the matching saved preprocessing module and artifact."""
import joblib
import pandas as pd


def load_artifact(model_path):
    return joblib.load(model_path)


def predict_raw_patient(age, sex, evidence_tokens, artifact, preprocessing_module):
    """Predict one raw patient row. Score is uncalibrated; never use as diagnosis."""
    frame = pd.DataFrame([{"AGE": float(age), "SEX": str(sex).upper(),
                           "EVIDENCES": str(list(evidence_tokens))}])
    X, unmapped = preprocessing_module.build_features(frame, artifact["schema"], return_unmapped=True)
    if artifact.get("selected_preprocessing_strategy", "").startswith("B:"):
        for code, median_value in artifact["ordinal_medians"].items():
            X.loc[X[code] < 0, code] = median_value
    if unmapped:
        raise ValueError(f"Unmapped evidence tokens: {unmapped}")
    model = artifact["model"]
    probabilities = model.predict_proba(X)[0]
    pred_id = int(probabilities.argmax())
    disease = artifact["class_names"][pred_id]
    risk_group = "HIGH-RISK" if disease in artifact["high_risk_diseases"] else "NOT IN DEFINED HIGH-RISK GROUP"
    return {"disease": disease, "risk_group": risk_group,
            "uncalibrated_model_score": float(probabilities[pred_id])}
