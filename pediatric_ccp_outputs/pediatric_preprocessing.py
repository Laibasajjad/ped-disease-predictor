"""Preprocessing shared by the notebook, the interface and the saved model artifact.

build_features(frame, schema) turns raw DDXPlus rows (AGE, SEX, EVIDENCES) into the
exact feature matrix the model was trained on. It also reports every evidence token
that could NOT be mapped to a feature column, so nothing is dropped silently.
"""
import ast
import numpy as np
import pandas as pd


def parse_evidence_tokens(value):
    if isinstance(value, (list, tuple)):
        return [str(x) for x in value]
    if isinstance(value, dict):
        return [str(k) for k, v in value.items() if v]
    if value is None or (not isinstance(value, str) and pd.isna(value)):
        return []
    parsed = ast.literal_eval(value) if isinstance(value, str) else value
    if isinstance(parsed, (list, tuple)):
        return [str(x) for x in parsed]
    return []


def token_parts(token):
    if "_@_" in token:
        code, value = token.split("_@_", 1)
        return code, value
    return token, None


def build_features(frame, schema, return_unmapped=False):
    feature_names = list(schema["feature_names"])
    col_index = {c: i for i, c in enumerate(feature_names)}
    binary_codes = set(schema["binary_feature_codes"])
    multi_codes = set(schema["multi_codes"])
    ordinal_codes = list(schema["ordinal_codes"])
    ordinal_set = set(ordinal_codes)
    nominal_codes = set(schema["nominal_codes"])
    nominal_categories = schema["nominal_categories"]
    bincat_codes = list(schema["binary_categorical_codes"])
    bincat_set = set(bincat_codes)
    positive_value = schema.get("binary_categorical_positive_value", {})

    n = len(frame)
    X = np.zeros((n, len(feature_names)), dtype=np.float32)
    unmapped = []  # (row position, token) for every token that did not reach a feature column

    ages = pd.to_numeric(frame["AGE"], errors="coerce").to_numpy(dtype=float)
    sexes = frame["SEX"].astype(str).str.upper().to_numpy()
    evidences = frame["EVIDENCES"].to_numpy()

    for r in range(n):
        tokens = parse_evidence_tokens(evidences[r])
        present = set()
        for token in tokens:
            code, value = token_parts(token)
            present.add(code)

            # Binary evidence presence.
            if value is None and code in binary_codes:
                X[r, col_index[code]] = 1.0
                continue

            # Multi-valued evidence: one active column per observed value.
            if value is not None and code in multi_codes:
                col = f"{code}_@_{value}"
                if col in col_index:
                    X[r, col_index[col]] = 1.0
                else:
                    unmapped.append((r, token))
                continue

            # Ordinal values preserve their numeric ordering.
            if code in ordinal_set:
                try:
                    X[r, col_index[code]] = float(int(value)) if value is not None else -1.0
                    if value is None:
                        unmapped.append((r, token))
                except (TypeError, ValueError):
                    X[r, col_index[code]] = -1.0
                    unmapped.append((r, token))
                X[r, col_index[f"{code}__MISSING"]] = 0.0
                continue

            # Nominal values use fixed metadata-derived one-hot columns.
            if code in nominal_codes:
                if value in nominal_categories[code]:
                    selected = value
                else:
                    selected = "__MISSING__"
                    unmapped.append((r, token))
                X[r, col_index[f"{code}__{selected}"]] = 1.0
                continue

            # Binary categorical evidence: the positive value is encoded as 1, other values as 0.
            if code in bincat_set:
                X[r, col_index[code]] = 1.0 if value == positive_value.get(code, "V_12") else 0.0
                X[r, col_index[f"{code}__MISSING"]] = 0.0
                continue

            # Anything else has no feature column.
            unmapped.append((r, token))

        # Mark absent ordinal and binary-categorical evidence explicitly.
        for c in ordinal_codes:
            if c not in present:
                X[r, col_index[c]] = -1.0
                X[r, col_index[f"{c}__MISSING"]] = 1.0
        for c in bincat_codes:
            if c not in present:
                X[r, col_index[f"{c}__MISSING"]] = 1.0

        X[r, col_index["AGE"]] = ages[r]
        X[r, col_index["SEX_M"]] = 1.0 if sexes[r] == "M" else 0.0

        # Derived features: number of observed evidence tokens and proportion of
        # metadata evidence codes represented in the patient's input.
        X[r, col_index["OBSERVED_EVIDENCE_COUNT"]] = float(len(tokens))
        all_evidence_codes = schema.get("all_evidence_codes", [])
        X[r, col_index["EVIDENCE_CODE_COVERAGE"]] = (
            float(len(present)) / float(len(all_evidence_codes)) if all_evidence_codes else 0.0
        )

    X_df = pd.DataFrame(X, index=frame.index, columns=feature_names)
    return (X_df, unmapped) if return_unmapped else X_df
