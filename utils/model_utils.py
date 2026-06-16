import os
import tensorflow as tf
import numpy as np
import pandas as pd

def load_hastai_model(model_path):
    """
    Loads the trained Keras model from model_path.
    """
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found at: {model_path}. Please run train_model.py first.")
    return tf.keras.models.load_model(model_path)

def predict_sign(model, landmarks, classes):
    """
    Given a list of 63 features (landmarks relative to wrist),
    returns the predicted class and confidence.
    """
    input_data = np.array([landmarks], dtype=np.float32)
    predictions = model.predict(input_data, verbose=0)
    class_idx = np.argmax(predictions[0])
    confidence = predictions[0][class_idx]
    return classes[class_idx], float(confidence)

def get_mock_landmarks(sign):
    """
    Returns a 63-feature vector representing the selected sign.
    First, it tries to read a real sample from data/dataset.csv.
    If the dataset is missing or doesn't contain the sign, it falls back to a hardcoded representation.
    """
    dataset_path = "data/dataset.csv"
    if os.path.exists(dataset_path):
        try:
            df = pd.read_csv(dataset_path)
            sample = df[df["label"] == sign].first_valid_index()
            if sample is not None:
                # Extract columns after 'label'
                features = df.loc[sample].drop("label").values.astype(float).tolist()
                return features
        except Exception:
            pass # Fallback to hardcoded values
            
    # Hardcoded fallback landmark definitions (offset coordinates relative to wrist)
    # 21 points * 3 coordinates (x, y, z)
    mock_shapes = {
        "Hello": [
            # Wrist
            0.0, 0.0, 0.0,
            # Thumb
            0.1, -0.1, -0.01, 0.2, -0.2, -0.02, 0.3, -0.3, -0.03, 0.4, -0.35, -0.04,
            # Index
            0.15, -0.25, -0.01, 0.2, -0.45, -0.02, 0.22, -0.65, -0.03, 0.23, -0.8, -0.04,
            # Middle
            0.05, -0.28, 0.0, 0.06, -0.5, -0.01, 0.07, -0.72, -0.02, 0.08, -0.9, -0.03,
            # Ring
            -0.05, -0.26, 0.01, -0.08, -0.48, 0.0, -0.09, -0.68, -0.01, -0.1, -0.85, -0.02,
            # Pinky
            -0.15, -0.2, 0.02, -0.2, -0.38, 0.01, -0.22, -0.52, 0.0, -0.23, -0.68, -0.01
        ],
        "Yes": [
            # Wrist
            0.0, 0.0, 0.0,
            # Fist coordinates (folded fingers close to wrist)
            0.05, -0.08, -0.01, 0.1, -0.15, -0.02, 0.12, -0.18, -0.03, 0.13, -0.2, -0.04,
            0.06, -0.12, -0.01, 0.08, -0.2, -0.02, 0.08, -0.22, -0.02, 0.07, -0.24, -0.02,
            0.02, -0.14, -0.01, 0.03, -0.22, -0.02, 0.03, -0.24, -0.02, 0.02, -0.25, -0.02,
            -0.02, -0.13, 0.0, -0.03, -0.21, -0.01, -0.03, -0.23, -0.01, -0.04, -0.24, -0.01,
            -0.06, -0.1, 0.01, -0.08, -0.18, 0.0, -0.08, -0.2, 0.0, -0.09, -0.21, 0.0
        ],
        "No": [
            # Wrist
            0.0, 0.0, 0.0,
            # Index and Middle extended, others folded
            0.06, -0.08, -0.01, 0.12, -0.14, -0.02, 0.16, -0.16, -0.02, 0.18, -0.18, -0.03,
            # Index (extended)
            0.05, -0.25, -0.01, 0.08, -0.45, -0.02, 0.1, -0.65, -0.03, 0.11, -0.78, -0.04,
            # Middle (extended)
            0.0, -0.26, 0.0, 0.0, -0.48, -0.01, 0.0, -0.68, -0.02, 0.0, -0.8, -0.03,
            # Ring (folded)
            -0.05, -0.12, 0.01, -0.07, -0.2, 0.0, -0.07, -0.22, 0.0, -0.07, -0.24, 0.0,
            # Pinky (folded)
            -0.1, -0.1, 0.02, -0.14, -0.18, 0.01, -0.14, -0.2, 0.01, -0.15, -0.21, 0.01
        ],
        "Thanks": [
            # Wrist
            0.0, 0.0, 0.0,
            # Slightly angled flat hand
            0.08, -0.1, -0.01, 0.15, -0.2, -0.02, 0.22, -0.28, -0.03, 0.28, -0.32, -0.04,
            0.12, -0.23, -0.01, 0.16, -0.4, -0.02, 0.17, -0.55, -0.03, 0.18, -0.7, -0.04,
            0.04, -0.25, 0.0, 0.05, -0.44, -0.01, 0.05, -0.6, -0.02, 0.06, -0.75, -0.03,
            -0.04, -0.24, 0.01, -0.06, -0.42, 0.0, -0.07, -0.57, -0.01, -0.08, -0.71, -0.02,
            -0.12, -0.2, 0.02, -0.16, -0.34, 0.01, -0.18, -0.46, 0.0, -0.19, -0.58, -0.01
        ],
        "Help": [
            # Wrist
            0.0, 0.0, 0.0,
            # Thumbs up (Thumb fully extended upward, others folded)
            0.05, -0.12, -0.01, 0.12, -0.24, -0.02, 0.16, -0.36, -0.03, 0.18, -0.48, -0.04,
            # Folded fingers
            0.04, -0.12, -0.01, 0.06, -0.2, -0.02, 0.06, -0.22, -0.02, 0.05, -0.24, -0.02,
            0.0, -0.14, -0.01, 0.02, -0.22, -0.02, 0.02, -0.24, -0.02, 0.01, -0.25, -0.02,
            -0.04, -0.13, 0.0, -0.05, -0.21, -0.01, -0.05, -0.23, -0.01, -0.06, -0.24, -0.01,
            -0.08, -0.1, 0.01, -0.1, -0.18, 0.0, -0.1, -0.2, 0.0, -0.11, -0.21, 0.0
        ]
    }
    
    return mock_shapes.get(sign, mock_shapes["Hello"])
