from flask import Flask, request, jsonify
import joblib
import pandas as pd

app = Flask(__name__)

# Load trained ML model
model = joblib.load("model.pkl")


# Home route
@app.route('/')
def home():
    return "ML Prediction API is Running!"


# Prediction API
@app.route("/predict", methods=["POST"])
def prediction():

    # Get input data from user
    data = request.get_json()

    hours = data["hours"]

    # Convert input into DataFrame
    input_data = pd.DataFrame({
        "hours": [hours]
    })

    # Predict using trained model
    predicted_marks = model.predict(input_data)

    # Return prediction as JSON
    return jsonify({
        "predicted_marks": float(predicted_marks[0])
    })


if __name__ == "__main__":
    app.run(debug=True)