# 🎤 Emotion Recognition from Speech using Deep Learning

## 📌 Project Overview

This project is a Deep Learning-based Speech Emotion Recognition (SER) system that predicts human emotions from speech audio files.

The model extracts **Mel-Frequency Cepstral Coefficients (MFCC)** from speech signals and uses a **CNN + LSTM** neural network to classify emotions.

---

## 🎯 Objective

To recognize human emotions such as:

- 😀 Happy
- 😢 Sad
- 😠 Angry
- 😨 Fearful
- 😐 Neutral
- 😌 Calm
- 🤢 Disgust
- 😲 Surprised

from speech audio recordings.

---

## 🧠 Technologies Used

- Python
- TensorFlow / Keras
- Librosa
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- Joblib

---

## 📊 Emotion Labels

| Code | Emotion |
|------|----------|
| 01 | Neutral |
| 02 | Calm |
| 03 | Happy |
| 04 | Sad |
| 05 | Angry |
| 06 | Fearful |
| 07 | Disgust |
| 08 | Surprised |

---

## ⚙️ Features Used

The project extracts:

- Mel-Frequency Cepstral Coefficients (MFCC)

Number of MFCC Features:

```
40
```

## 🚀 How to Run

### 1. Clone the repository

```bash
git clone https://github.com/yourusername/Emotion-Recognition.git
```

### 2. Install Dependencies

```bash
pip install tensorflow librosa numpy pandas matplotlib seaborn scikit-learn joblib
```

## 🎵 Predict New Audio

Example:

```python
predict_emotion("test.wav")
```

Output:

```
Predicted Emotion : Happy
```

---

## 💾 Output Files

After training, the project generates:

```
emotion_model.keras

label_encoder.pkl
```reated for educational and academic purposes.
