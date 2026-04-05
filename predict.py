"""
Inference script for Mouse Behavior Classifier.

Usage:
    python predict.py --file data/X.npy
    python predict.py --sample 0
"""

import argparse
import numpy as np
import pandas as pd
import tensorflow as tf

NUM_FRAMES = 30
NUM_KEYPOINTS = 14


def load_model_and_labels():
    try:
        model = tf.keras.models.load_model("model/best_model.h5")
    except Exception:
        print("No trained model found. Run: python main.py first.")
        exit(1)
    labels_df = pd.read_csv("data/labels.csv")
    return model, labels_df["behavior"].tolist()


def predict(model, X, class_names):
    probs = model.predict(X, verbose=0)
    preds = np.argmax(probs, axis=1)
    for i, (pred, prob) in enumerate(zip(preds, probs)):
        print(f"Sample {i:3d} → {class_names[pred]:20s} ({prob[pred]*100:.1f}%)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--file", type=str, default="data/X.npy")
    parser.add_argument("--sample", type=int, default=None)
    args = parser.parse_args()

    model, class_names = load_model_and_labels()

    X = np.load(args.file)
    if args.sample is not None:
        X = X[args.sample : args.sample + 1]

    X = X.reshape(X.shape[0], NUM_FRAMES, NUM_KEYPOINTS * 2)
    predict(model, X, class_names)


if __name__ == "__main__":
    main()
