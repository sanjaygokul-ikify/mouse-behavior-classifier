import tensorflow as tf
from tensorflow.keras import layers, Model


def build_cnn_lstm_model(num_frames, num_features, num_classes, lstm_units=128, dropout=0.3):
    """
    CNN-LSTM model for mouse behavior classification from pose keypoint sequences.

    Args:
        num_frames   : Number of frames per sequence (timesteps)
        num_features : Number of features per frame (num_keypoints * 2)
        num_classes  : Number of behavior classes
        lstm_units   : Number of LSTM hidden units
        dropout      : Dropout rate

    Returns:
        Compiled Keras model
    """
    inputs = layers.Input(shape=(num_frames, num_features), name="keypoint_sequence")

    # CNN block — extract spatial patterns within each frame via 1D convolutions
    x = layers.Conv1D(64, kernel_size=3, activation="relu", padding="same")(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.Conv1D(128, kernel_size=3, activation="relu", padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(dropout)(x)

    # LSTM block — model temporal dependencies across frames
    x = layers.LSTM(lstm_units, return_sequences=True)(x)
    x = layers.LSTM(lstm_units // 2)(x)
    x = layers.Dropout(dropout)(x)

    # Classification head
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(dropout)(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="behavior_output")(x)

    model = Model(inputs, outputs, name="MouseBehaviorClassifier")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model
