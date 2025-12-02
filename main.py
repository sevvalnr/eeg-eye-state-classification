
import os
import pathlib
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from scipy.io import arff
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)


# -----------------------------
# Config
# -----------------------------

BASE_DIR = pathlib.Path(__file__).parent
DATA_PATH = BASE_DIR / "data" / "EEG Eye State.arff"
MODEL_PATH = BASE_DIR / "eeg_eye_state_model.pkl"
RANDOM_STATE = 42
TEST_SIZE = 0.2


# -----------------------------
# Data loading & preprocessing
# -----------------------------


def load_eeg_eye_state_arff(path: pathlib.Path) -> pd.DataFrame:
    """
    Load the EEG Eye State dataset from an ARFF file into a pandas DataFrame.

    The dataset has 14 EEG channels as features and one target column
    indicating eye state: 0 = open, 1 = closed.
    """
    if not path.exists():
        raise FileNotFoundError(f"ARFF file not found at: {path}")

    data, meta = arff.loadarff(str(path))
    df = pd.DataFrame(data)

    for col in df.select_dtypes([object]).columns:
        df[col] = df[col].apply(
            lambda x: x.decode("utf-8") if isinstance(x, (bytes, bytearray)) else x
        )

    return df


def split_features_target(df: pd.DataFrame):
    """
    Split DataFrame into features (X) and target (y).

    In the UCI EEG Eye State dataset, the last column is the target:
    0 -> eyes open, 1 -> eyes closed.
    """
    # Assume last column is the label
    feature_cols = df.columns[:-1]
    target_col = df.columns[-1]

    X = df[feature_cols].astype(float).values
    y = df[target_col].astype(int).values

    return X, y, feature_cols, target_col


def train_test_scale(
    X: np.ndarray,
    y: np.ndarray,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
):
    """
    Split into train/test and apply standard scaling based on training data.
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    return X_train_scaled, X_test_scaled, y_train, y_test, scaler


# -----------------------------
# Model training & evaluation
# -----------------------------


def train_random_forest(
    X_train: np.ndarray,
    y_train: np.ndarray,
    random_state: int = RANDOM_STATE,
) -> RandomForestClassifier:
    """
    Train a RandomForest classifier on the EEG Eye State data.
    """
    clf = RandomForestClassifier(
        n_estimators=200,
        max_depth=None,
        random_state=random_state,
        n_jobs=-1,
    )
    clf.fit(X_train, y_train)
    return clf


def evaluate_model(
    clf: RandomForestClassifier,
    X_test: np.ndarray,
    y_test: np.ndarray,
):
    """
    Print evaluation metrics and return them.
    """
    y_pred = clf.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    print(f"\nTest Accuracy: {acc:.4f}\n")

    print("Classification Report:\n")
    print(
        classification_report(
            y_test,
            y_pred,
            target_names=["eyes_open (0)", "eyes_closed (1)"],
        )
    )

    cm = confusion_matrix(y_test, y_pred)
    print("Confusion Matrix:\n")
    print(cm)

    return acc, cm, y_pred


def plot_confusion_matrix(cm: np.ndarray, out_path: pathlib.Path | None = None):
    """
    Plot and optionally save the confusion matrix heatmap.
    """
    plt.figure(figsize=(5, 4))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Pred Open", "Pred Closed"],
        yticklabels=["True Open", "True Closed"],
    )
    plt.title("Confusion Matrix - EEG Eye State")
    plt.tight_layout()

    if out_path is not None:
        plt.savefig(out_path)
    else:
        plt.show()


# -----------------------------
# Feature importance
# -----------------------------


def plot_feature_importance(
    clf: RandomForestClassifier,
    feature_names,
    top_k: int = 14,
    out_path: pathlib.Path | None = None,
):
    """
    Plot feature importances from RandomForest.
    """
    importances = clf.feature_importances_
    indices = np.argsort(importances)[::-1][:top_k]

    sorted_features = [feature_names[i] for i in indices]
    sorted_importances = importances[indices]

    plt.figure(figsize=(8, 5))
    sns.barplot(x=sorted_importances, y=sorted_features)
    plt.xlabel("Importance")
    plt.ylabel("Feature")
    plt.title("Feature Importances (RandomForest)")
    plt.tight_layout()

    if out_path is not None:
        plt.savefig(out_path)
    else:
        plt.show()


# -----------------------------
# Main pipeline
# -----------------------------


def main():
    print("Loading EEG Eye State dataset...")
    df = load_eeg_eye_state_arff(DATA_PATH)
    print(f"Loaded dataset with shape: {df.shape}")

    X, y, feature_cols, target_col = split_features_target(df)
    print(f"Features: {len(feature_cols)} | Target column: {target_col}")

    X_train, X_test, y_train, y_test, scaler = train_test_scale(X, y)
    print(f"Train size: {X_train.shape[0]} | Test size: {X_test.shape[0]}")

    print("\nTraining RandomForest model...")
    clf = train_random_forest(X_train, y_train)

    print("\nEvaluating model...")
    acc, cm, y_pred = evaluate_model(clf, X_test, y_test)

    # Save model + scaler together
    print(f"\nSaving model to: {MODEL_PATH}")
    joblib.dump(
        {
            "model": clf,
            "scaler": scaler,
            "feature_names": list(feature_cols),
        },
        MODEL_PATH,
    )

    # Plots
    plots_dir = BASE_DIR / "plots"
    plots_dir.mkdir(exist_ok=True)

    cm_path = plots_dir / "confusion_matrix.png"
    fi_path = plots_dir / "feature_importance.png"

    print(f"\nSaving confusion matrix plot to: {cm_path}")
    plot_confusion_matrix(cm, cm_path)

    print(f"Saving feature importance plot to: {fi_path}")
    plot_feature_importance(clf, feature_cols, out_path=fi_path)

    print("\nDone.")


if __name__ == "__main__":
    main()
