import pandas as pd
import joblib

model = joblib.load("churn_model.joblib")

customers = pd.read_csv("new_customers.csv")

probabilities = model.predict_proba(customers)[:, 1]


predictions = model.predict(customers)

customers["Churn_Probability"] = probabilities

customers["Predicted_Churn"] = [
    "Yes" if p == 1 else "No"
    for p in predictions
]

customers.to_csv("predictions.csv", index=False)

print(customers[
    ["Churn_Probability", "Predicted_Churn"]
])