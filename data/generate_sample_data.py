"""
Generate synthetic mouse pose estimation data for demonstration.
Each sample: sequence of 30 frames, each frame has 14 keypoints (x,y) = 28 features.
"""

import numpy as np
import pandas as pd
import os

BEHAVIORS = [
    "grooming", "rearing", "sniffing", "chasing", "mounting",
    "following", "attacking", "fleeing", "huddling", "digging",
    "drinking", "eating", "resting", "walking", "running",
    "jumping", "freezing", "circling", "head_bobbing", "tail_rattling",
    "whisker_twitching", "nose_poking", "wall_climbing", "burrowing",
    "stretching", "yawning", "scratching", "pawing", "sniffing_object", "social_contact"
]

NUM_FRAMES = 30
NUM_KEYPOINTS = 14
SAMPLES_PER_CLASS = 60
RANDOM_SEED = 42

np.random.seed(RANDOM_SEED)


def generate_behavior_sequence(behavior_idx, num_frames=NUM_FRAMES, num_kp=NUM_KEYPOINTS):
    """Generate a synthetic keypoint sequence characteristic of each behavior."""
    base = np.random.randn(num_frames, num_kp * 2) * 0.1
    # Add behavior-specific motion patterns
    freq = 0.5 + behavior_idx * 0.1
    amplitude = 0.3 + (behavior_idx % 5) * 0.1
    t = np.linspace(0, 2 * np.pi, num_frames)
    pattern = amplitude * np.sin(freq * t + behavior_idx)
    base[:, 0] += pattern          # x of keypoint 0
    base[:, 1] += pattern * 0.5   # y of keypoint 0
    base[:, 2] += np.cos(freq * t) * amplitude
    return base.flatten()


def main():
    os.makedirs("data", exist_ok=True)
    sequences, labels = [], []

    for class_idx, behavior in enumerate(BEHAVIORS):
        for _ in range(SAMPLES_PER_CLASS):
            seq = generate_behavior_sequence(class_idx)
            sequences.append(seq)
            labels.append(class_idx)

    X = np.array(sequences)
    y = np.array(labels)

    np.save("data/X.npy", X)
    np.save("data/y.npy", y)

    label_df = pd.DataFrame({"class_id": range(len(BEHAVIORS)), "behavior": BEHAVIORS})
    label_df.to_csv("data/labels.csv", index=False)

    print(f"Generated {len(X)} samples across {len(BEHAVIORS)} behaviors")
    print(f"Shape: X={X.shape}, y={y.shape}")
    print("Saved to data/X.npy, data/y.npy, data/labels.csv")


if __name__ == "__main__":
    main()
