from flask import Flask, render_template, request, jsonify
import pickle
import numpy as np

app = Flask(__name__)

# Load model
model = pickle.load(open("elasticnet_model.pkl", "rb"))

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    try:
        day = float(request.form["day"])
        month = float(request.form["month"])
        vehicles = float(request.form["active_vehicles"])
        holiday = float(request.form["is_holiday"])

        features = np.array([[day, month, vehicles, holiday]])

        prediction = model.predict(features)[0]

        return jsonify({"prediction": round(prediction, 2)})

    except Exception as e:
        return jsonify({"error": str(e)})

if __name__ == "__main__":
    app.run(debug=True)
