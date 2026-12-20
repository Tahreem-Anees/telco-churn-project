# reload_check.py
# Job: show that the saved model can be loaded again and used on a NEW customer.

import joblib
import pandas as pd
import sklearn

MODEL_PATH = "models/best_pipeline.joblib"  # saved by hyperparameter_search.py

if __name__ == "__main__":
    # Step 1: load the saved pipeline from the file
    model = joblib.load(MODEL_PATH)
    print("Model loaded. scikit-learn version:", sklearn.__version__)

    # Step 2: make ONE new customer.
    # Change the values below to try a different customer.
    new_customer = pd.DataFrame([{
        "gender": "Female",
        "SeniorCitizen": 0,
        "Partner": "No",
        "Dependents": "No",
        "tenure": 2,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "Fiber optic",
        "OnlineSecurity": "No",
        "OnlineBackup": "No",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "No",
        "StreamingMovies": "No",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 70.0,
        "TotalCharges": 140.0,
    }])
    print("\nNew customer:")
    print(new_customer.T)

    # Step 3: predict. The pipeline cleans the row by itself.
    prediction = model.predict(new_customer)[0]            # 1 = leaves, 0 = stays
    probability = model.predict_proba(new_customer)[0][1]  # chance of leaving

    print("\nChance of leaving:", f"{probability:.0%}")
    if prediction == 1:
        print("Prediction: this customer is likely to LEAVE.")
    else:
        print("Prediction: this customer is likely to STAY.")