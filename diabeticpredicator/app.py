from flask import Flask, request, render_template
import pickle
import numpy as np

app = Flask(__name__)

# --- LOAD MODEL AND SCALER ---
# Make sure "Model" folder exists and contains these files
try:
    model = pickle.load(open('Model/model.pkl', 'rb'))
    scaler = pickle.load(open('Model/scal.pkl', 'rb'))
except FileNotFoundError:
    print("Error: Model or Scaler file not found. Check your 'Model' folder.")

@app.route("/")
def index():
    # Shows the main form
    return render_template("index.html")

@app.route("/predictdata", methods=['GET', 'POST'])
def predict_datapoint():
    if request.method == "POST":
        # 1. Get data from form
        Pregnancies = int(request.form.get("Pregnancies"))
        Glucose = float(request.form.get("Glucose"))
        BloodPressure = float(request.form.get("BloodPressure"))
        SkinThickness = float(request.form.get("SkinThickness"))
        Insulin = float(request.form.get("Insulin"))
        BMI = float(request.form.get("BMI"))
        DiabetesPedigreeFunction = float(request.form.get("DiabetesPedigreeFunction"))
        Age = float(request.form.get("Age"))

        # 2. Preprocess Data
        new_data = scaler.transform([[Pregnancies, Glucose, BloodPressure, SkinThickness, Insulin, BMI, DiabetesPedigreeFunction, Age]])
        
        # 3. Predict
        prediction = model.predict(new_data)

        if prediction[0] == 1:
            result = 'Diabetic'
        else:
            result = 'Non-Diabetic'

        # 4. Show Result
        return render_template('single_prediction.html', result=result)

    # If method is GET, just show the form again
    return render_template("index.html")

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)