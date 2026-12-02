"""Optional Chapter 23 API; run locally with python app.py."""
from pathlib import Path

import joblib
from flask import Flask, jsonify, request

app = Flask(__name__)
model = joblib.load(Path(__file__).parent / "moment_predictor.joblib")


@app.get("/")
def index():
    return jsonify(message="POST a JSON object with a text field to /predict.")


@app.post("/predict")
def predict():
    content = request.get_json(silent=True)
    text = content.get("text") if isinstance(content, dict) else None
    if not isinstance(text, str) or not text.strip():
        return jsonify(error="Provide a nonempty string in the text field."), 400
    if len(text) > 5000:
        return jsonify(error="Text must contain at most 5000 characters."), 400
    return jsonify(prediction=str(model.predict([text])[0]))


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
