import joblib
import pandas as pd
import numpy as np


# ---------------- LOAD ALL MODELS & ARTIFACTS ----------------
def load_models(models_dir="models"):
    return {
        "svm": joblib.load(f"{models_dir}/svm_model.joblib"),
        "nb": joblib.load(f"{models_dir}/nb_model.joblib"),
        "ensemble": joblib.load(f"{models_dir}/ensemble_model.joblib"),
        "feature_cols": joblib.load(f"{models_dir}/feature_columns.joblib"),
        "full_feature_cols": joblib.load(f"{models_dir}/full_feature_columns.joblib"),
        "scaler": joblib.load(f"{models_dir}/scaler.joblib"),
        "imputer": joblib.load(f"{models_dir}/imputer.joblib"),
    }


# ---------------- PREDICTION WITH APT ----------------
def predict(models, input_dict, use_ensemble=True):
    # Convert input to DataFrame
    df = pd.DataFrame([input_dict])

    # Ensure correct column order and fill missing features
    df = df.reindex(columns=models["full_feature_cols"], fill_value=0)

    # Convert all to float (required by sklearn)
    df = df.astype(float)

    # Apply preprocessing artifacts
    df_imputed = pd.DataFrame(
        models["imputer"].transform(df),
        columns=df.columns
    )

    df_scaled = pd.DataFrame(
        models["scaler"].transform(df_imputed),
        columns=df.columns
    )

    # Select trained features
    X_final = df_scaled[models["feature_cols"]]

    # ---------------- MODEL PROBABILITIES ----------------
    if use_ensemble:
        probs = models["ensemble"].predict_proba(X_final)[0]
        classes = models["ensemble"].classes_
    else:
        probs_svm = models["svm"].predict_proba(X_final)[0]
        probs_nb = models["nb"].predict_proba(X_final)[0]
        probs = (probs_svm + probs_nb) / 2
        classes = models["svm"].classes_

    result = dict(zip(classes, probs))

    # ---------------- ADAPTIVE PREDICTION THRESHOLD (APT) ----------------
    critical_symptoms = [
        "ShortnessOfBreath",
        "ChestTightness",
        "Coughing"
    ]

    critical_count = sum(
        1 for symptom in critical_symptoms if input_dict.get(symptom, 0) == 1
    )

    # Apply override if 2 or more critical symptoms are present
    if critical_count >= 2:
        result["unstable"] = 0.85
        result["stable"] = 0.15

    # ---------------- FINAL DECISION ----------------
    pred = max(result, key=result.get)

    return pred, result
