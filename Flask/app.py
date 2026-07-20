import os
import joblib
import numpy as np
import pandas as pd

from flask import Flask, render_template, request

app = Flask(__name__)

# Load model and scaler
model = joblib.load("rdf.pkl")
scaler = joblib.load("scaler.pkl")


@app.route("/")
def home():
    return render_template("home.html")


@app.route("/predict")
def predict():
    return render_template("input.html")


@app.route("/submit", methods=["POST"])
def submit():

    input_feature = [float(x) for x in request.form.values()]

    columns = [
        "Gender",
        "Married",
        "Dependents",
        "Education",
        "Self_Employed",
        "ApplicantIncome",
        "CoapplicantIncome",
        "LoanAmount",
        "Loan_Amount_Term",
        "Credit_History",
        "Property_Area"
    ]

    data = pd.DataFrame([input_feature], columns=columns)

    # Scale input
    data = scaler.transform(data)

    prediction = model.predict(data)[0]

    if prediction == 1:
        result = "Loan Will be Approved ✅"
    else:
        result = "Loan Will NOT be Approved ❌"

    return render_template("output.html", result=result)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(debug=True, port=port)