# 🤟 Real-Time Sign Language Phrase Recognition

A computer vision and deep learning application that recognizes predefined sign language phrases in real time using webcam input, MediaPipe hand landmarks and a Long Short-Term Memory (LSTM) neural network.

## 📌 Project Overview

Sign language is an essential communication medium for many people who are deaf or hard of hearing. This project explores an AI-based approach to recognizing dynamic hand gestures and converting them into readable text.

Unlike alphabet-level recognition systems, this application focuses on recognizing predefined phrases using sequential hand movements.

## ✨ Key Features

- Real-time webcam-based gesture recognition
- MediaPipe hand landmark detection
- LSTM-based sequential gesture classification
- Recognition of 10 predefined phrases
- Real-time confidence percentage and progress bar
- Hand detection status indicator
- Recent prediction history
- Interactive OpenCV interface

## 🛠️ Technology Stack

| Technology | Purpose |
|---|---|
| Python | Application development |
| OpenCV | Video capture and user interface |
| MediaPipe | Hand landmark detection |
| TensorFlow / Keras | Deep learning and inference |
| NumPy | Numerical and sequence processing |
| LSTM | Temporal gesture classification |

## 🏗️ System Architecture

```mermaid
flowchart TD
    A[Webcam Input] --> B[Frame Acquisition]
    B --> C[MediaPipe Hand Detection]
    C --> D[Hand Landmark Extraction]
    D --> E[63 Features per Frame]
    E --> F[30-Frame Sequence]
    F --> G[Trained LSTM Model]
    G --> H[Phrase Classification]
    H --> I{Confidence Above 60 Percent?}
    I -->|Yes| J[Display Recognized Phrase]
    I -->|No| K[Show Sign Prompt]
    J --> L[OpenCV User Interface]
    K --> L
```

## 📊 Dataset

| Parameter | Value |
|---|---|
| Number of classes | 10 |
| Sequences per class | 30 |
| Total sequences | 300 |
| Frames per sequence | 30 |
| Hand landmarks | 21 |
| Coordinates per landmark | 3 |
| Features per frame | 63 |
| Model input shape | 30 × 63 |

## 🗣️ Supported Phrases

1. Hello
2. Goodbye
3. Please
4. Thank You
5. Excuse Me
6. How Are You?
7. What Is Your Name?
8. Nice to Meet You
9. I Love You
10. Good Morning

## 📂 Repository Structure

```text
Sign-Language-Recognition/
├── frontend/
├── model/
│   └── sign_language_model.h5
├── scripts/
│   └── final_ui_app.py
├── utils/
│   └── mediapipe_utils.py
├── .gitignore
├── LICENSE
├── README.md
└── output.png.png
```

## ⚙️ Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/Rithika0824/Sign-Language-Recognition.git
cd Sign-Language-Recognition
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

Activate on Windows:

```bash
venv\Scripts\activate
```

Activate on Linux or macOS:

```bash
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install opencv-python mediapipe tensorflow numpy
```

### 4. Run the application

```bash
python scripts/final_ui_app.py
```

A working webcam is required.

Press `q` to exit the application.

## 🧠 How It Works

1. Capture live video frames through the webcam.
2. Detect hand landmarks using MediaPipe.
3. Extract spatial coordinates from 21 hand landmarks.
4. Maintain a rolling sequence of 30 frames.
5. Pass the sequence to the trained LSTM model.
6. Predict the corresponding phrase.
7. Display predictions above the confidence threshold of 0.6.
8. Display confidence, hand detection status and recent predictions.

## 📸 Application Output

![Sign Language Recognition Output](output.png.png)

## 📈 Model Performance

The initial project reports approximately 80% accuracy.

Further evaluation using a documented test split, confusion matrix, precision, recall and F1-score is required to establish model performance reliably.

## ⚠️ Limitations

- Supports only predefined phrases.
- Performance may vary across users and lighting conditions.
- Limited training dataset.
- Requires clear hand visibility.
- Does not provide complete sign language translation.

## 🔮 Future Enhancements

- Expand the gesture vocabulary.
- Collect a larger and more diverse dataset.
- Improve recognition across different users.
- Explore two-handed gesture recognition.
- Integrate text-to-speech functionality.
- Improve model evaluation and real-time inference performance.

## 👩‍💻 Author

**Rithika S**

B.E. Electronics and Communication Engineering  
Sathyabama Institute of Science and Technology

[LinkedIn](https://www.linkedin.com/in/rithika-srila-s/) |
[GitHub](https://github.com/Rithika0824)

## 📄 License

This project is licensed under the MIT License.
