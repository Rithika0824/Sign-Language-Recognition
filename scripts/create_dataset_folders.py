import os
import numpy as np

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

# Path to dataset folder
DATA_PATH = os.path.join("dataset")

# Number of sequences per action
no_sequences = 30

# Create folders
for action in actions:
    for sequence in range(no_sequences):
        try:
            os.makedirs(os.path.join(DATA_PATH, action, str(sequence)))
        except:
            pass

print("Dataset folder structure created!")