import pandas as pd
from sklearn.linear_model import LinearRegression

# ---- Load finance data ----
finance = pd.read_csv("finance_data.csv")

# ---- Feature selection ----
# Ensure your CSV has at least 'ticket_count', 'hours_used', and 'spend' columns
X = finance[['ticket_count', 'hours_used']]
y = finance['spend']

# ---- Model training ----
model = LinearRegression()
model.fit(X, y)

# ---- Prediction ----
predicted_spend = model.predict(X)
finance['predicted_spend'] = predicted_spend

# ---- Output results ----
print("Model coefficients:", model.coef_)
print("Model intercept:", model.intercept_)
print(finance[['ticket_count', 'hours_used', 'spend', 'predicted_spend']].head())

# ---- Optional: save output for dashboard use ----
finance.to_csv("finance_with_predictions.csv", index=False)