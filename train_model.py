import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping

# Define configuration constants
CLASSES = ["Hello", "Yes", "No", "Thanks", "Help"]
DATASET_PATH = "data/dataset.csv"
MODEL_DIR = "model"
MODEL_PATH = os.path.join(MODEL_DIR, "hastAI_model.h5")

def generate_dummy_data():
    """
    Generates synthetic dummy data if no real dataset exists.
    This helps test the pipeline end-to-end without a webcam.
    """
    print("Dataset not found. Generating dummy dataset for testing...")
    os.makedirs("data", exist_ok=True)
    
    samples = []
    for label in CLASSES:
        for _ in range(100):
            # Generate 63 random float coordinates
            landmarks = np.random.uniform(-0.5, 0.5, 63).tolist()
            samples.append([label] + landmarks)
            
    header = ["label"]
    for i in range(21):
        header.extend([f"x_{i}", f"y_{i}", f"z_{i}"])
        
    df = pd.DataFrame(samples, columns=header)
    df.to_csv(DATASET_PATH, index=False)
    print(f"Dummy dataset created at: {DATASET_PATH} (500 samples)")

def main():
    # 1. Load data
    if not os.path.exists(DATASET_PATH):
        generate_dummy_data()
        
    print(f"Loading dataset from: {DATASET_PATH}...")
    df = pd.read_csv(DATASET_PATH)
    
    # 2. Preprocess data
    X = df.drop(columns=["label"]).values
    y_raw = df["label"].values
    
    # Map labels to integers to ensure consistent class mappings
    class_map = {name: idx for idx, name in enumerate(CLASSES)}
    print("Class mappings:", class_map)
    
    y = np.array([class_map[label] for label in y_raw])
    
    # 3. Train/Test Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"Dataset Split: Train={len(X_train)} samples, Test={len(X_test)} samples")
    
    # 4. Define model architecture
    model = Sequential([
        Dense(128, activation='relu', input_shape=(63,)),
        Dropout(0.3),
        Dense(64, activation='relu'),
        Dropout(0.3),
        Dense(len(CLASSES), activation='softmax')
    ])
    
    # 5. Compile model
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    
    model.summary()
    
    # 6. Train model
    print("Starting training...")
    early_stopping = EarlyStopping(
        monitor='val_loss', 
        patience=10, 
        restore_best_weights=True,
        verbose=1
    )
    
    history = model.fit(
        X_train, y_train,
        epochs=50,
        batch_size=16,
        validation_split=0.2,
        callbacks=[early_stopping],
        verbose=1
    )
    
    # 7. Evaluate model
    print("\nEvaluating model on test set...")
    loss, accuracy = model.evaluate(X_test, y_test, verbose=0)
    print(f"Test Loss: {loss:.4f}")
    print(f"Test Accuracy: {accuracy * 100:.2f}%")
    
    y_pred_probs = model.predict(X_test)
    y_pred = np.argmax(y_pred_probs, axis=1)
    
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=CLASSES))
    
    # 8. Save model
    os.makedirs(MODEL_DIR, exist_ok=True)
    model.save(MODEL_PATH)
    print(f"Model saved successfully to: {MODEL_PATH}")

if __name__ == "__main__":
    main()
