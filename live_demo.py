import pathlib
import time

import cv2
import joblib
import numpy as np
import pandas as pd
from scipy.io import arff

BASE_DIR = pathlib.Path(__file__).parent
DATA_PATH = BASE_DIR / "data" / "EEG Eye State.arff"
MODEL_PATH = BASE_DIR / "eeg_eye_state_model.pkl"


def load_model_and_scaler(path: pathlib.Path):
    if not path.exists():
        raise FileNotFoundError(f"Model file not found: {path}")

    bundle = joblib.load(path)
    model = bundle["model"]
    scaler = bundle["scaler"]
    feature_names = bundle["feature_names"]
    return model, scaler, feature_names


def load_eeg_data(path: pathlib.Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"ARFF file not found: {path}")

    data, meta = arff.loadarff(str(path))
    df = pd.DataFrame(data)

    # bytes -> string
    for col in df.select_dtypes([object]).columns:
        df[col] = df[col].apply(
            lambda x: x.decode("utf-8") if isinstance(x, (bytes, bytearray)) else x
        )

    return df


def prepare_features(df: pd.DataFrame, feature_names):
    X = df[feature_names].astype(float).values
    y = df[df.columns[-1]].astype(int).values
    return X, y


def main():
    print("Loading trained model...")
    model, scaler, feature_names = load_model_and_scaler(MODEL_PATH)

    print("Loading EEG dataset...")
    df = load_eeg_data(DATA_PATH)
    X, y = prepare_features(df, feature_names)

    print(f"Data shape: {X.shape}, labels: {np.unique(y)}")

    X_scaled = scaler.transform(X)

    print("Opening webcam...")
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam (VideoCapture(0) failed).")

    i = 0
    fps_target = 20  
    delay = 1.0 / fps_target

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Failed to read frame from webcam.")
                break

            eeg_sample = X_scaled[i].reshape(1, -1)
            y_true = y[i]
            y_pred = model.predict(eeg_sample)[0]
            proba = model.predict_proba(eeg_sample)[0]

            label_true = "Open" if y_true == 0 else "Closed"
            label_pred = "Open" if y_pred == 0 else "Closed"

            text_line1 = f"EEG Pred: {label_pred}  (p_open={proba[0]:.2f}, p_closed={proba[1]:.2f})"
            text_line2 = f"True label (from dataset): {label_true}"

            # Webcam frame üzerine yaz
            h, w, _ = frame.shape
            cv2.putText(
                frame,
                text_line1,
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )
            cv2.putText(
                frame,
                text_line2,
                (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 255),
                2,
                cv2.LINE_AA,
            )

            cv2.putText(
                frame,
                "Press 'q' to quit",
                (10, h - 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )

            cv2.imshow("EEG Eye State - Live Demo (Webcam Background)", frame)

            # sıradaki EEG örneğine geç
            i = (i + 1) % len(X_scaled)

            key = cv2.waitKey(int(delay * 1000)) & 0xFF
            if key == ord("q"):
                break

    finally:
        cap.release()
        cv2.destroyAllWindows()
        print("Webcam released, demo finished.")


if __name__ == "__main__":
    main()
