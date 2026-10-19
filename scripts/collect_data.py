import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2
import numpy as np
import mediapipe as mp
from utils.mediapipe_utils import mediapipe_detection, draw_landmarks, extract_keypoints

# List of phrases
actions = [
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
]

DATA_PATH = os.path.join("dataset")

no_sequences = 30
sequence_length = 30

mp_hands = mp.solutions.hands

cap = cv2.VideoCapture(0)

with mp_hands.Hands(
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5) as hands:

    for action in actions:
        for sequence in range(no_sequences):
            for frame_num in range(sequence_length):

                ret, frame = cap.read()

                image, results = mediapipe_detection(frame, hands)

                draw_landmarks(image, results)

                keypoints = extract_keypoints(results)

                npy_path = os.path.join(DATA_PATH, action, str(sequence), str(frame_num))

                np.save(npy_path, keypoints)

                cv2.putText(
                    image,
                    f"Recording {action} Seq:{sequence}",
                    (10,40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0,255,0),
                    2
                )

                cv2.imshow("Collecting Data", image)

                if cv2.waitKey(10) & 0xFF == ord('q'):
                    break

cap.release()
cv2.destroyAllWindows()