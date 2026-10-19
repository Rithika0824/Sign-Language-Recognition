import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from flask import Flask, request, jsonify
from flask_cors import CORS
import numpy as np
from tensorflow.keras.models import load_model

app = Flask(__name__)
CORS(app)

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

@app.route("/predict", methods=["POST"])
def predict():

    data = request.json["sequence"]

    sequence = np.array(data)

    prediction = model.predict(np.expand_dims(sequence, axis=0))[0]

    result = actions[np.argmax(prediction)]

    confidence = float(np.max(prediction))

    return jsonify({
        "prediction": result,
        "confidence": confidence
    })

if __name__ == "__main__":
    app.run(debug=True)