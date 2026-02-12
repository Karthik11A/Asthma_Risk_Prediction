import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.feature_selection import mutual_info_classif
import joblib
import os


def preprocess(
    df,
    target_col="Diagnosis",
    n_features=6,
    fit=False,
    artifacts_path="models"
):
    df = df.copy()

    # ---------------- DROP NON-PREDICTIVE COLUMNS ----------------
    drop_cols = ["PatientID", "DoctorInCharge"]
    for col in drop_cols:
        if col in df.columns:
            df.drop(columns=[col], inplace=True)

    X = df.drop(columns=[target_col]) if target_col in df.columns else df.copy()
    y = df[target_col] if target_col in df.columns else None

    # ---------------- HANDLE CATEGORICAL FEATURES ----------------
    for col in X.select_dtypes(include=["object"]).columns:
        X[col] = X[col].astype("category").cat.codes

    # ---------------- LOAD OR FIT IMPUTER ----------------
    imputer_path = f"{artifacts_path}/imputer.joblib"
    scaler_path = f"{artifacts_path}/scaler.joblib"
    feature_cols_path = f"{artifacts_path}/feature_columns.joblib"
    full_feature_cols_path = f"{artifacts_path}/full_feature_columns.joblib"

    if fit:
        imputer = SimpleImputer(strategy="median")
        X_imputed = pd.DataFrame(
            imputer.fit_transform(X),
            columns=X.columns
        )
    else:
        imputer = joblib.load(imputer_path)
        X_imputed = pd.DataFrame(
            imputer.transform(X),
            columns=X.columns
        )

    # ---------------- LOAD OR FIT SCALER ----------------
    if fit:
        scaler = StandardScaler()
        X_scaled = pd.DataFrame(
            scaler.fit_transform(X_imputed),
            columns=X.columns
        )
    else:
        scaler = joblib.load(scaler_path)
        X_scaled = pd.DataFrame(
            scaler.transform(X_imputed),
            columns=X.columns
        )

    # ---------------- FEATURE SELECTION ----------------
    sel_cols = X_scaled.columns

    if fit and y is not None:
        y_enc = y.copy()
        if y.dtype != "O":
            y_enc = y.map({0: "stable", 1: "unstable"})
        y_enc = LabelEncoder().fit_transform(y_enc)

        mi = mutual_info_classif(X_scaled, y_enc, random_state=0)
        sel_cols = (
            pd.Series(mi, index=X_scaled.columns)
            .sort_values(ascending=False)
            .head(n_features)
            .index
        )

        # Save artifacts
        os.makedirs(artifacts_path, exist_ok=True)
        joblib.dump(list(X.columns), full_feature_cols_path)
        joblib.dump(imputer, imputer_path)
        joblib.dump(scaler, scaler_path)
        joblib.dump(list(sel_cols), feature_cols_path)

    else:
        sel_cols = joblib.load(feature_cols_path)

    X_final = X_scaled[sel_cols]

    return X_final, y
