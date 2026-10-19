# 🤟 Real-Time Sign Language Phrase Recognition System

AI-powered system that recognizes sign language phrases in real time using MediaPipe and LSTM.

---

## 🚀 Features
- Real-time gesture recognition using webcam
- MediaPipe hand landmark detection (21 points)
- LSTM model for sequence learning
- Phrase-level recognition (not just alphabets)
- Confidence score display

---

## 🧠 Tech Stack
- Python
- OpenCV
- MediaPipe
- TensorFlow / Keras
- NumPy

---

## 📊 Dataset
- 10 phrases
- 30 sequences per phrase
- 30 frames per sequence
- 63 features per frame

---

## ⚙️ How It Works
Webcam → Landmarks → Sequence → LSTM → Prediction

---

## ▶️ Run
```bash
python scripts/final_ui_app.py
```
---
## 📸 Output

![Output](output.png.png)

---

## 🎯 Result
Real-time prediction with ~80% accuracy.
