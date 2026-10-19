import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import cv2
import mediapipe as mp
from utils.mediapipe_utils import mediapipe_detection, draw_landmarks, extract_keypoints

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

        print(keypoints.shape)

        cv2.imshow("Test Landmarks", image)

        if cv2.waitKey(10) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()