from flask import Flask, jsonify
import joblib
from datetime import datetime

app = Flask(__name__)

model = joblib.load("parking_model.pkl")

@app.route("/prediction")

def get_prediction():

    now = datetime.now()

    hour = now.hour
    day = now.weekday()

    prediction = model.predict([[hour, day]])

    capacity = 100
    free_spaces = capacity - int(prediction[0])

    return jsonify({
        "predicted_occupancy": int(prediction[0]),
        "predicted_free_spaces": free_spaces
    })

if __name__ == "__main__":
    app.run(port=5000)