import numpy as np
import os
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical

# same phrases used earlier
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

DATA_PATH = "dataset"

no_sequences = 30
sequence_length = 30

label_map = {label:num for num,label in enumerate(actions)}

sequences, labels = [], []

for action in actions:
    for sequence in range(no_sequences):

        window = []

        for frame_num in range(sequence_length):

            res = np.load(os.path.join(DATA_PATH, action, str(sequence), f"{frame_num}.npy"))

            window.append(res)

        sequences.append(window)
        labels.append(label_map[action])

X = np.array(sequences)

y = to_categorical(labels).astype(int)

print("X shape:", X.shape)
print("y shape:", y.shape)

np.save("X.npy", X)
np.save("y.npy", y)

print("Dataset prepared and saved!")