import mediapipe as mp
import numpy as np
import cv2

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils


def mediapipe_detection(image, model):

    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    results = model.process(image)
    image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

    return image, results


def draw_landmarks(image, results):

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            mp_drawing.draw_landmarks(
                image,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS
            )


def extract_keypoints(results):

    if results.multi_hand_landmarks:

        hand = results.multi_hand_landmarks[0]

        keypoints = np.array([
            [lm.x, lm.y, lm.z] for lm in hand.landmark
        ]).flatten()

    else:

        keypoints = np.zeros(63)

    return keypoints