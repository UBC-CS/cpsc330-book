"""Chapter 23: one Flask application with a web form and a JSON API."""
from pathlib import Path

import joblib
from flask import Flask, jsonify, render_template, request

app = Flask(__name__)
model = joblib.load(Path(__file__).parent / "moment_predictor.joblib")


def predict_moment(text):
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Please describe a happy moment first.")
    if len(text) > 5000:
        raise ValueError("Please use at most 5000 characters.")
    return str(model.predict([text])[0])


@app.route("/", methods=["GET", "POST"])
def index():
    text, prediction, error = "", None, None
    if request.method == "POST":
        text = request.form.get("text", "")
        try:
            prediction = predict_moment(text)
        except ValueError as exc:
            error = str(exc)
    return render_template("home.html", text=text, prediction=prediction, error=error)


@app.post("/predict")
def predict():
    content = request.get_json(silent=True)
    text = content.get("text") if isinstance(content, dict) else None
    try:
        return jsonify(prediction=predict_moment(text))
    except ValueError as exc:
        return jsonify(error=str(exc)), 400


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
