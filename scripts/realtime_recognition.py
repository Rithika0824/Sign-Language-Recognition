import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2
import numpy as np
import mediapipe as mp
from tensorflow.keras.models import load_model
from utils.mediapipe_utils import mediapipe_detection, draw_landmarks, extract_keypoints

# load trained model
model = load_model("model/sign_language_model.h5")

# same phrases used during training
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
sentence = []

threshold = 0.5

mp_hands = mp.solutions.hands
cap = cv2.VideoCapture(0)

with mp_hands.Hands(
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5) as hands:

    while cap.isOpened():

        ret, frame = cap.read()

        image, results = mediapipe_detection(frame, hands)

        draw_landmarks(image, results)

        keypoints = extract_keypoints(results)

        sequence.append(keypoints)

        sequence = sequence[-30:]

        if len(sequence) >= 30:

            res = model.predict(np.expand_dims(sequence, axis=0))[0]

            if res[np.argmax(res)] > threshold:

                predicted_action = actions[np.argmax(res)]

                if len(sentence) > 0:
                    if predicted_action != sentence[-1]:
                        sentence.append(predicted_action)
                else:
                    sentence.append(predicted_action)

            if len(sentence) > 5:
                sentence = sentence[-5:]

        # display prediction
        cv2.rectangle(image, (0,0), (640,40), (245,117,16), -1)

        cv2.putText(
            image,
            ' '.join(sentence),
            (10,30),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (255,255,255),
            2,
            cv2.LINE_AA
        )

        cv2.imshow("Real Time Sign Recognition", image)

        if cv2.waitKey(10) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()