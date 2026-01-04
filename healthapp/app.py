from flask import Flask, request, render_template
import pickle
import numpy as np

app = Flask(__name__)

# --- LOAD MODELS AND SCALERS ---
# Ensure your folder is named "Model" (capital M) to match this code
try:
    
    caner = pickle.load(open('Model/cancer_nb_model.pkl', 'rb'))
    canscale = pickle.load(open('Model/canscal.pkl', 'rb'))
    
    diabetes = pickle.load(open('Model/diabetes_tree_model.pkl', 'rb'))
    diascale = pickle.load(open('Model/decscal.pkl', 'rb'))  # Changed descal -> decscal
    
   
    insurance = pickle.load(open('Model/insurance_linear_model.pkl', 'rb'))

    
    heart = pickle.load(open('Model/svc_heart_model.pkl', 'rb')) # Changed heart_svc -> svc_heart

    print("✅ All models and scalers loaded successfully!")

except FileNotFoundError as e:
    print(f"❌ CRITICAL ERROR: File not found. Details: {e}")
    print("Please verify these exact filenames exist in your 'model' folder:")
    print(" - decscal.pkl")
    print(" - diabetes_tree_model.pkl")
    print(" - svc_heart_model.pkl")
    # This prevents the app from running with broken models
    diascale = None 
    heart = None

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/predidiabites", methods=['GET', 'POST'])
def predict_diabites():
    if request.method == "POST":
        # 1. Get data
        Pregnancies = int(request.form.get("Pregnancies"))
        Glucose = float(request.form.get("Glucose"))
        BloodPressure = float(request.form.get("BloodPressure"))
        SkinThickness = float(request.form.get("SkinThickness"))
        Insulin = float(request.form.get("Insulin"))
        BMI = float(request.form.get("BMI"))
        DiabetesPedigreeFunction = float(request.form.get("DiabetesPedigreeFunction"))
        Age = float(request.form.get("Age"))

        # 2. Preprocess
        new_data = diascale.transform([[Pregnancies, Glucose, BloodPressure, SkinThickness, Insulin, BMI, DiabetesPedigreeFunction, Age]])
        
        # 3. Predict
        prediction = diabetes.predict(new_data)

        if prediction[0] == 1:
            result = 'Diabetic'
        else:
            result = 'Non-Diabetic'
            
        return render_template('diabetes_prediction.html', result=result)
    
    # Show form if method is GET
    return render_template('diabetes.html')

@app.route("/predicancer", methods=['GET', 'POST'])
def predict_cancer():
    if request.method == "POST":
        # 1. Get data
        mean_radius = float(request.form.get("mean radius"))
        mean_texture = float(request.form.get("mean texture"))
        mean_perimeter = float(request.form.get("mean perimeter"))
        mean_area = float(request.form.get("mean area"))
        mean_smoothness = float(request.form.get("mean smoothness"))
        mean_compactness = float(request.form.get("mean compactness"))
        mean_concavity = float(request.form.get("mean concavity"))
        mean_concave_points = float(request.form.get("mean concave points"))
        mean_symmetry = float(request.form.get("mean symmetry"))

        radius_error = float(request.form.get("radius error"))
        perimeter_error = float(request.form.get("perimeter error"))
        area_error = float(request.form.get("area error"))
        compactness_error = float(request.form.get("compactness error"))
        concavity_error = float(request.form.get("concavity error"))
        concave_points_error = float(request.form.get("concave points error"))
        fractal_dimension_error = float(request.form.get("fractal dimension error"))
        
        worst_radius = float(request.form.get("worst radius"))
        worst_texture = float(request.form.get("worst texture"))
        worst_perimeter = float(request.form.get("worst perimeter"))
        worst_area = float(request.form.get("worst area"))
        worst_smoothness = float(request.form.get("worst smoothness"))
        worst_compactness = float(request.form.get("worst compactness"))
        worst_concavity = float(request.form.get("worst concavity"))
        worst_concave_points = float(request.form.get("worst concave points"))
        worst_symmetry = float(request.form.get("worst symmetry"))
        worst_fractal_dimension = float(request.form.get("worst fractal dimension"))

        # 2. Preprocess
        new_data = canscale.transform([[mean_radius, mean_texture, mean_perimeter, mean_area, mean_smoothness,
                                        mean_compactness, mean_concavity, mean_concave_points, mean_symmetry,
                                        radius_error, perimeter_error, area_error, compactness_error,
                                        concavity_error, concave_points_error, fractal_dimension_error,
                                        worst_radius, worst_texture, worst_perimeter, worst_area,
                                        worst_smoothness, worst_compactness, worst_concavity,
                                        worst_concave_points, worst_symmetry, worst_fractal_dimension]])
        
        # 3. Predict
        prediction = caner.predict(new_data)

        if prediction[0] == 1:
            result = 'Cancerous'
        else:
            result = 'Non-Cancerous'

        return render_template('cancer_prediction.html', result=result)

    # Show form if method is GET
    return render_template('cancer.html')

@app.route("/predictinsurance", methods=['GET', 'POST'])
def predict_insurance():
    if request.method == "POST":
        # 1. Get data
        age = int(request.form.get("age"))
        sex = request.form.get("sex")
        bmi = float(request.form.get("bmi"))
        children = int(request.form.get("children"))
        smoker = request.form.get("smoker")

        if sex == 'male':
            sex = 1
        else:
            sex = 0

        if smoker == 'yes':
            smoker = 1
        else:
            smoker = 0

        # Wrap in extra brackets [] to make it 2D array
        new_data = [[age, sex, bmi, children, smoker]]
        
        # 3. Predict
        prediction = insurance.predict(new_data)
        
        return render_template('insurance_prediction.html', result=round(prediction[0], 2))

    # Show form if method is GET
    return render_template('insurance.html')

@app.route("/predictheart", methods=['GET', 'POST'])
def predict_heart():
    if request.method == "POST":
        # 1. Get data
        age = int(request.form.get("age"))
        sex = request.form.get("sex")
        cp = int(request.form.get("cp"))
        trestbps = int(request.form.get("trestbps"))
        chol = int(request.form.get("chol"))
        fbs = int(request.form.get("fbs"))
        restecg = int(request.form.get("restecg"))
        thalach = int(request.form.get("thalach"))
        exang = int(request.form.get("exang"))
        oldpeak = float(request.form.get("oldpeak"))
        slope = int(request.form.get("slope"))
        ca = int(request.form.get("ca"))
        thal = int(request.form.get("thal"))

        if sex == 'male':
            sex = 1
        else:
            sex = 0

        newdata = [age, sex, cp, trestbps, chol, fbs, restecg, thalach, exang, oldpeak, slope, ca, thal]
        
        # 3. Predict
        prediction = heart.predict([newdata])

        if prediction[0] == 1:
            result = 'Heart Disease Detected'
        else:
            result = 'No Heart Disease Detected'
            
        return render_template('heart_prediction.html', result=result)

    # Show form if method is GET
    return render_template('heart.html')

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
# --- LOAD MODELS AND SCALERS ---