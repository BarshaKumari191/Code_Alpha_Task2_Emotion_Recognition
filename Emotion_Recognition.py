@@ -0,0 +1,504 @@
# ===============================
# PART 1 : IMPORT LIBRARIES
# ===============================

import os
import numpy as np
import pandas as pd
import librosa
import librosa.display
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

import tensorflow as tf

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Conv1D,
    MaxPooling1D,
    LSTM,
    Dense,
    Dropout,
    Flatten,
    BatchNormalization,
    Input
)

from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import EarlyStopping

# ===============================
# DATASET LOCATION
# ===============================

DATASET_PATH = "/content"

# ===============================
# EMOTION LABELS
# ===============================

emotion_dict = {
    "01": "neutral",
    "02": "calm",
    "03": "happy",
    "04": "sad",
    "05": "angry",
    "06": "fearful",
    "07": "disgust",
    "08": "surprised"
}

print("Libraries Loaded Successfully")
# ===============================
# FEATURE EXTRACTION FUNCTION
# ===============================

def extract_features(file_path):

    signal, sample_rate = librosa.load(
        file_path,
        sr=22050
    )

    mfcc = librosa.feature.mfcc(
        y=signal,
        sr=sample_rate,
        n_mfcc=40
    )

    mfcc = np.mean(mfcc.T, axis=0)

    return mfcc
    # ===============================
# LOAD DATASET
# ===============================

X = []
y = []

for root, dirs, files in os.walk(DATASET_PATH):

    for file in files:

        if file.endswith(".wav"):

            emotion = file.split("-")[2]

            feature = extract_features(
                os.path.join(root, file)
            )

            X.append(feature)
            y.append(emotion_dict[emotion])

print("Total Samples :", len(X))
# ===============================
# CONVERT TO NUMPY
# ===============================

X = np.array(X)
y = np.array(y)

print(X.shape)
print(y.shape)

# ===============================
# LABEL ENCODING
# ===============================

encoder = LabelEncoder()

y = encoder.fit_transform(y)

y = to_categorical(y)

print(y.shape)

# ===============================
# TRAIN TEST SPLIT
# ===============================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    shuffle=True
)

print(X_train.shape)
print(X_test.shape)

# ===============================
# RESHAPE FOR CNN/LSTM
# ===============================

X_train = X_train.reshape(
    X_train.shape[0],
    X_train.shape[1],
    1
)

X_test = X_test.reshape(
    X_test.shape[0],
    X_test.shape[1],
    1
)

print(X_train.shape)
print(X_test.shape)

# =====================================
# PART 2 : CNN + LSTM MODEL
# =====================================

model = Sequential()

# Add the Input layer first
model.add(Input(shape=(40, 1)))

# -----------------------------
# CNN Layer 1
# ------------------------------
model.add(
    Conv1D(
        filters=64,
        kernel_size=3,
        activation="relu"
    )
)

model.add(BatchNormalization())

model.add(
    MaxPooling1D(
        pool_size=2
    )
)

model.add(
    Dropout(0.30)
)

# -----------------------------
# CNN Layer 2
# -----------------------------
model.add(
    Conv1D(
        filters=128,
        kernel_size=3,
        activation="relu"
    )
)

model.add(BatchNormalization())

model.add(
    MaxPooling1D(
        pool_size=2
    )
)

model.add(
    Dropout(0.30)
)

# -----------------------------
# LSTM Layer
# -----------------------------
model.add(
    LSTM(
        128,
        return_sequences=False
    )
)

model.add(
    Dropout(0.40)
)

# -----------------------------
# Dense Layer
# -----------------------------
model.add(
    Dense(
        128,
        activation="relu"
    )
)

model.add(
    Dropout(0.40)
)

# -----------------------------
# Output Layer
# -----------------------------
model.add(
    Dense(
        y.shape[1],
        activation="softmax"
    )
)

# -----------------------------
# Compile Model
# -----------------------------
model.compile(

    optimizer="adam",

    loss="categorical_crossentropy",

    metrics=["accuracy"]

)

# -----------------------------
# Model Summary
# -----------------------------
model.summary()

# =====================================
# EARLY STOPPING
# =====================================

early_stop = EarlyStopping(

    monitor="val_loss",

    patience=5,

    restore_best_weights=True

)
# =====================================
# TRAIN MODEL
# =====================================

history = model.fit(

    X_train,

    y_train,

    validation_data=(X_test, y_test),

    epochs=50,

    batch_size=16, # Reduced batch size

    callbacks=[early_stop],

    verbose=1

)
# =====================================
# SAVE MODEL
# =====================================

model.save("emotion_model.keras")

print("Model Saved Successfully")

# =====================================
# SAVE LABEL ENCODER
# =====================================

import joblib

joblib.dump(
    encoder,
    "label_encoder.pkl"
)

print("Label Encoder Saved")

# ============================================
# PART 3 : EVALUATION + PREDICTION + SAVE MODEL
# ============================================

import numpy as np
import librosa
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# ============================================
# MODEL EVALUATION
# ============================================

loss, accuracy = model.evaluate(X_test, y_test, verbose=1)

print("\n==============================")
print("Test Loss :", loss)
print("Test Accuracy :", accuracy * 100)
print("==============================")

# ============================================
# PREDICTIONS
# ============================================

y_pred = model.predict(X_test)

y_pred_classes = np.argmax(y_pred, axis=1)

y_true = np.argmax(y_test, axis=1)

# ============================================
# CLASSIFICATION REPORT
# ============================================

print("\nClassification Report\n")

print(classification_report(
    y_true,
    y_pred_classes,
    target_names=encoder.classes_
))

# ============================================
# CONFUSION MATRIX
# ============================================

cm = confusion_matrix(
    y_true,
    y_pred_classes
)

plt.figure(figsize=(10,8))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=encoder.classes_,
    yticklabels=encoder.classes_
)

plt.xlabel("Predicted")
plt.ylabel("Actual")

plt.title("Confusion Matrix")

plt.show()

# ============================================
# ACCURACY GRAPH
# ============================================

plt.figure(figsize=(10,5))

plt.plot(
    history.history["accuracy"],
    label="Training Accuracy"
)

plt.plot(
    history.history["val_accuracy"],
    label="Validation Accuracy"
)

plt.xlabel("Epoch")

plt.ylabel("Accuracy")

plt.title("Model Accuracy")

plt.legend()

plt.show()

# ============================================
# LOSS GRAPH
# ============================================

plt.figure(figsize=(10,5))

plt.plot(
    history.history["loss"],
    label="Training Loss"
)

plt.plot(
    history.history["val_loss"],
    label="Validation Loss"
)

plt.xlabel("Epoch")

plt.ylabel("Loss")

plt.title("Model Loss")

plt.legend()

plt.show()

# ============================================
# SAVE MODEL
# ============================================

model.save("emotion_model.keras")

joblib.dump(
    encoder,
    "label_encoder.pkl"
)

print("\nModel Saved Successfully")

# ============================================
# PREDICT NEW AUDIO
# ============================================

def predict_emotion(audio_file):

    signal, sample_rate = librosa.load(
        audio_file,
        sr=22050
    )

    mfcc = librosa.feature.mfcc(
        y=signal,
        sr=sample_rate,
        n_mfcc=40
    )

    mfcc = np.mean(
        mfcc.T,
        axis=0
    )

    mfcc = mfcc.reshape(
        1,
        40,
        1
    )

    prediction = model.predict(
        mfcc,
        verbose=0
    )

    emotion = encoder.inverse_transform(
        [np.argmax(prediction)]
    )

    print("\nPredicted Emotion :", emotion[0])

# ============================================
# TEST WITH YOUR OWN AUDIO
# ============================================

# Example:
# predict_emotion("/content/test.wav")
