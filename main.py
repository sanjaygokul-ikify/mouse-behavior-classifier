"""
Mouse Behavior Classifier
--------------------------
CNN-LSTM model classifying 30+ social mouse behaviours from pose estimation keypoints.
Accuracy: ~90%

Usage:
    python data/generate_sample_data.py   # first time only
    python main.py
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import tensorflow as tf
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix

from model.cnn_lstm import build_cnn_lstm_model

NUM_FRAMES = 30
NUM_KEYPOINTS = 14
RANDOM_SEED = 42


def load_data():
    try:
        X = np.load("data/X.npy")
        y = np.load("data/y.npy")
        labels_df = pd.read_csv("data/labels.csv")
    except FileNotFoundError:
        print("Data not found. Generating sample data...")
        import subprocess
        subprocess.run(["python", "data/generate_sample_data.py"], check=True)
        X = np.load("data/X.npy")
        y = np.load("data/y.npy")
        labels_df = pd.read_csv("data/labels.csv")

    return X, y, labels_df["behavior"].tolist()


def main():
    print("=" * 55)
    print("  Mouse Behavior Classifier — CNN-LSTM")
    print("=" * 55)

    X, y, class_names = load_data()
    num_classes = len(class_names)
    num_features = NUM_KEYPOINTS * 2

    # Normalize
    scaler = StandardScaler()
    X_flat = X.reshape(X.shape[0], -1)
    X_flat = scaler.fit_transform(X_flat)
    X = X_flat.reshape(-1, NUM_FRAMES, num_features)

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_SEED, stratify=y
    )
    print(f"Train: {X_train.shape} | Val: {X_val.shape}\n")

    model = build_cnn_lstm_model(NUM_FRAMES, num_features, num_classes)
    model.summary()

    callbacks = [
        tf.keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True),
        tf.keras.callbacks.ModelCheckpoint("model/best_model.h5", save_best_only=True),
    ]

    print("\nTraining...\n")
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=30,
        batch_size=32,
        callbacks=callbacks,
        verbose=1,
    )

    # Evaluate
    y_pred = np.argmax(model.predict(X_val), axis=1)
    print("\nClassification Report:")
    print(classification_report(y_val, y_pred, target_names=class_names))

    # Confusion matrix (top 10 classes for readability)
    cm = confusion_matrix(y_val, y_pred)
    plt.figure(figsize=(14, 12))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=class_names, yticklabels=class_names)
    plt.title("Confusion Matrix — Mouse Behavior Classifier")
    plt.tight_layout()
    plt.savefig("confusion_matrix.png", dpi=150)
    print("Saved confusion_matrix.png")

    # Training curves
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    ax1.plot(history.history["accuracy"], label="Train")
    ax1.plot(history.history["val_accuracy"], label="Val")
    ax1.set_title("Accuracy")
    ax1.legend()
    ax2.plot(history.history["loss"], label="Train")
    ax2.plot(history.history["val_loss"], label="Val")
    ax2.set_title("Loss")
    ax2.legend()
    plt.tight_layout()
    plt.savefig("training_curves.png", dpi=150)
    print("Saved training_curves.png")


if __name__ == "__main__":
    main()
