import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Load Dataset

df = pd.read_csv("Car_data.csv")

# Remove unnecessary column

if "Unnamed: 0" in df.columns:
  df = df.drop("Unnamed: 0", axis=1)

# Keep only numerical features

df = df[
[
"vehicle_age",
"km_driven",
"mileage",
"engine",
"max_power",
"seats",
"selling_price",
]
]

print("Dataset Shape:", df.shape)

# Features and Target

x = df.drop("selling_price", axis=1)
y = df["selling_price"]

print("x shape:", x.shape)
print("y shape:", y.shape)

# Train Test Split

x_train, x_test, y_train, y_test = train_test_split(
x,
y,
test_size=0.2,
random_state=42
)

print("x_train:", x_train.shape)
print("x_test:", x_test.shape)

# Train Model

model = LinearRegression()

model.fit(x_train, y_train)

print("Model Training Completed")

# Predictions

predictions = model.predict(x_test)

print("\nFirst 10 Predictions:")
print(predictions[:10])

# Evaluation

mae = mean_absolute_error(y_test, predictions)

mse = mean_squared_error(y_test, predictions)

rmse = np.sqrt(mse)

r2 = r2_score(y_test, predictions)

print("\nModel Evaluation")
print("MAE:", mae)
print("MSE:", mse)
print("RMSE:", rmse)
print("R2 Score:", r2)

# Save Model

joblib.dump(model, "car_price_model.pkl")

print("\nModel Saved Successfully!")
print("File Name: car_price_model.pkl")
