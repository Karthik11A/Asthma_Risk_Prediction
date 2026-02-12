import argparse
import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import VotingClassifier
from sklearn.metrics import classification_report, accuracy_score
import joblib
from src.preprocessing import preprocess
from imblearn.combine import SMOTEENN

def train(data_path, target="Diagnosis"):
    df = pd.read_csv(data_path)

    # Map target if numeric
    if target == "Diagnosis" and df[target].dtype in [int, float]:
        df[target] = df[target].map({0: "stable", 1: "unstable"})

    # Increase features number to 15 (feature selection inside preprocess)
    X, y = preprocess(df, target_col=target, n_features=15, fit=True, artifacts_path="models")

    # Balance data with SMOTEENN
    smote_enn = SMOTEENN(random_state=42)
    X_resampled, y_resampled = smote_enn.fit_resample(X, y)

    # Stratified split after resampling
    X_train, X_test, y_train, y_test = train_test_split(
        X_resampled, y_resampled, test_size=0.2, random_state=42, stratify=y_resampled
    )

    # Hyperparameter tuning for SVM with balanced class weights
    param_grid = {
        'C': [0.1, 1, 10],
        'kernel': ['rbf', 'linear'],
        'gamma': ['scale', 'auto'],
        'class_weight': ['balanced']
    }
    grid = GridSearchCV(SVC(probability=True, random_state=42), param_grid, cv=StratifiedKFold(5), n_jobs=-1)
    grid.fit(X_train, y_train)
    best_svm = grid.best_estimator_

    # Train Naive Bayes on training set
    nb = GaussianNB()
    nb.fit(X_train, y_train)

    # Ensemble Voting Classifier with explicit weights favoring SVM
    ensemble = VotingClassifier(estimators=[('svm', best_svm), ('nb', nb)], voting='soft', weights=[0.7, 0.3])
    ensemble.fit(X_train, y_train)

    # Evaluate
    preds = ensemble.predict(X_test)
    print("== Ensemble Voting Classifier ==")
    print(classification_report(y_test, preds, zero_division=0))
    print("Accuracy:", accuracy_score(y_test, preds))

    # Save models & artifacts
    joblib.dump(best_svm, "models/svm_model.joblib")
    joblib.dump(nb, "models/nb_model.joblib")
    joblib.dump(ensemble, "models/ensemble_model.joblib")
    print("All models saved to models/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, help="CSV dataset path")
    parser.add_argument("--target", default="Diagnosis", help="Target column name")
    args = parser.parse_args()
    train(args.data, target=args.target)