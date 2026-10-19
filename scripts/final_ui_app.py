import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2
import numpy as np
import mediapipe as mp
from tensorflow.keras.models import load_model
from utils.mediapipe_utils import mediapipe_detection, draw_landmarks, extract_keypoints

# Load model
model = load_model("model/sign_language_model.h5")

actions = np.array([
"hello",
"goodbye",
"please",
"thank_you",
"excuse_me",
"how_are_you",
"what_is_your_name",
"nice_to_meet_you",
"i_love_you",
"good_morning"
])

sequence = []
history = []
threshold = 0.6

mp_hands = mp.solutions.hands
cap = cv2.VideoCapture(0)

with mp_hands.Hands(
        min_detection_confidence=0.6,
        min_tracking_confidence=0.6) as hands:

    while cap.isOpened():

        ret, frame = cap.read()
        if not ret:
            break

        image, results = mediapipe_detection(frame, hands)
        draw_landmarks(image, results)

        keypoints = extract_keypoints(results)

        sequence.append(keypoints)
        sequence = sequence[-30:]

        prediction = ""
        confidence = 0

        if len(sequence) >= 30:

            res = model.predict(np.expand_dims(sequence, axis=0))[0]

            confidence = np.max(res)
            predicted = actions[np.argmax(res)]

            if confidence > threshold:

                prediction = predicted

                if len(history) == 0 or predicted != history[-1]:
                    history.append(predicted)

                if len(history) > 5:
                    history = history[-5:]

        height, width, _ = image.shape

        # ---------------- TITLE BAR ----------------
        cv2.rectangle(image,(0,0),(width,60),(20,20,20),-1)

        cv2.putText(image,
                    "Sign Language Phrase Recognition",
                    (20,40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0,255,200),
                    2)


        # ---------------- PREDICTION CARD ----------------
        cv2.rectangle(image,(10,70),(width-10,160),(40,40,40),-1)

        if prediction == "":
            prediction_text = "Show Sign"
        else:
            prediction_text = prediction.upper()

        cv2.putText(image,
                    prediction_text,
                    (40,130),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.6,
                    (0,255,200),
                    3)

        # ---------------- CONFIDENCE BAR ----------------
        cv2.rectangle(image,(40,170),(340,190),(60,60,60),-1)

        bar = int(300 * confidence)

        cv2.rectangle(image,(40,170),(40+bar,190),(0,255,120),-1)

        cv2.putText(image,
                    f"{confidence*100:.1f} %",
                    (360,188),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255,255,255),
                    1)

        # ---------------- BOTTOM LOG ----------------
        log_text = " | ".join(history[-5:])

        cv2.putText(image,
                    log_text,
                    (20,height-20),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (180,180,180),
                    1)
        # ---------------- HAND STATUS BOX ----------------
        cv2.rectangle(image,(width-220,50),(width-10,90),(40,40,40),-1)

        if results.multi_hand_landmarks:
            status_text = "Hand Detected"
            color = (0,255,120)
        else:
            status_text = "No Hand Detected"
            color = (0,0,255)

        cv2.putText(image,
                    status_text,
                    (width-210,75),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    color,
                    2)

        cv2.imshow("Sign Language Phrase Recognition", image)

        if cv2.waitKey(10) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()

