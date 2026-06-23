import streamlit as st
import joblib

model = joblib.load("car_price_model.pkl")

st.title("Used Car Price Prediction")

vehicle_age = st.number_input("Vehicle Age", min_value=0)
km_driven = st.number_input("KM Driven", min_value=0)
mileage = st.number_input("Mileage", min_value=0.0)
engine = st.number_input("Engine", min_value=0)
max_power = st.number_input("Max Power", min_value=0.0)
seats = st.number_input("Seats", min_value=1)

predict_button = st.button("Predict Price")

if predict_button:
    input_data = [[vehicle_age, km_driven, mileage, engine, max_power, seats]]

    prediction = model.predict(input_data)

    st.success(f"Estimated Price: ₹ {prediction[0]:,.0f}")