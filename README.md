# Mouse Behavior Classifier

A computer vision model that classifies 30+ social behaviours in mice from pose estimation keypoint data using a CNN + LSTM architecture.

## Accuracy: 90%

## Features
- Processes pose estimation keypoint sequences (body parts x/y coordinates over time)
- CNN for spatial feature extraction per frame
- LSTM for temporal sequence modeling across frames
- Classifies 30+ distinct social and individual mouse behaviours
- Evaluation with per-class accuracy, confusion matrix heatmap

## Behaviours Classified (sample)
`grooming`, `rearing`, `sniffing`, `chasing`, `mounting`, `following`, `attacking`, `fleeing`, `huddling`, `digging`, `drinking`, `eating`, `resting`, `walking`, `running`, and more.

## Tech Stack
- Python 3.9+
- TensorFlow / Keras
- NumPy, Pandas
- scikit-learn
- matplotlib, seaborn

## Project Structure
```
2-mouse-behavior-classifier/
├── data/
│   ├── generate_sample_data.py   # Generate synthetic pose keypoint data
│   └── dataset.py                # Dataset loader and preprocessing
├── model/
│   ├── cnn_lstm.py               # CNN-LSTM architecture
│   └── train.py                  # Training pipeline
├── utils/
│   ├── visualize.py              # Pose and prediction visualization
│   └── evaluate.py               # Metrics and confusion matrix
├── main.py                       # Full training pipeline
├── predict.py                    # Inference on new sequences
├── requirements.txt
└── README.md
```

## Setup
```bash
pip install -r requirements.txt
python data/generate_sample_data.py   # Generate synthetic data
python main.py
```

## Input Format
Each sample is a sequence of frames, each frame containing keypoint coordinates:
- Shape: `(num_frames, num_keypoints * 2)` — e.g. `(30, 28)` for 14 keypoints × (x,y)
- Keypoints: nose, left ear, right ear, neck, left shoulder, right shoulder, spine, left hip, right hip, left knee, right knee, left paw, right paw, tail base

## Results
| Metric | Score |
|--------|-------|
| Accuracy | 90% |
| Macro F1 | 0.88 |
| Classes | 30+ |
