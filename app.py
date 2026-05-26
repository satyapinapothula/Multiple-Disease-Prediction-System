from flask import Flask, render_template, request
import numpy as np
import pickle

app = Flask(__name__)

# Load model
loaded_model = pickle.load(
    open("saved_models/diabetes_model.sav", "rb")
)

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():

    input_data = [
        float(request.form["Pregnancies"]),
        float(request.form["Glucose"]),
        float(request.form["BloodPressure"]),
        float(request.form["SkinThickness"]),
        float(request.form["Insulin"]),
        float(request.form["BMI"]),
        float(request.form["DiabetesPedigreeFunction"]),
        float(request.form["Age"])
    ]

    # Convert input
    input_array = np.asarray(input_data)
    input_reshaped = input_array.reshape(1, -1)

    # Prediction
    prediction = loaded_model.predict(input_reshaped)

    if prediction[0] == 0:
        result = "The person is NOT diabetic"
    else:
        result = "The person is diabetic"

    return render_template("index.html", prediction_text=result)

if __name__ == "__main__":
    app.run(debug=True)