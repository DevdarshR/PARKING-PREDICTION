# from flask import Flask, jsonify
# import joblib
# from datetime import datetime

# app = Flask(__name__)

# model = joblib.load("parking_model.pkl")

# @app.route("/prediction")

# def get_prediction():

#     now = datetime.now()

#     hour = now.hour
#     day = now.weekday()

#     prediction = model.predict([[hour, day]])

#     capacity = 100
#     free_spaces = capacity - int(prediction[0])

#     return jsonify({
#         "predicted_occupancy": int(prediction[0]),
#         "predicted_free_spaces": free_spaces
#     })

# if __name__ == "__main__":

#     app.run(port=5000)
# from flask import Flask, jsonify
# import joblib
# from datetime import datetime

# app = Flask(__name__)

# model = joblib.load("parking_model.pkl")

# @app.route("/prediction")

# def get_prediction():

#     now = datetime.now()

#     hour = now.hour
#     day = now.weekday()

#     prediction = model.predict([[hour, day]])

#     capacity = 100
#     free_spaces = capacity - int(prediction[0])



#     return jsonify({
#         "predicted_occupancy": int(prediction[0]),
#         "predicted_free_spaces": free_spaces
#     })

# if __name__ == "__main__":
#     app.run(port=5000)

from flask import Flask, jsonify
from flask_cors import CORS
import joblib
from datetime import datetime

app = Flask(__name__)

# Enable CORS for all domains and all routes
CORS(app)

model = joblib.load("parking_model.pkl")

@app.route("/prediction", methods=["GET","POST","PUT","DELETE","OPTIONS"])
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
    app.run(host="0.0.0.0", port=5000)
