import streamlit as st
import pickle
import numpy as np
import pandas as pd

model = pickle.load(open("model.pkl", "rb"))
features = pickle.load(open("features.pkl", "rb"))

st.title("Customer Churn Prediction")

# Example inputs (adjust based on your dataset)
age = st.number_input("Age", min_value=18, max_value=100)
total_charges = st.number_input("Total Charges", min_value=0.0)
payment_method = st.selectbox("Payment Method", ["CreditCard", "DebitCard", "PayPal"])

if st.button("Predict"):

    input_dict = {feature: 0 for feature in features}

    input_dict["Age"] = age
    input_dict["TotalCharges"] = total_charges

    # Handle one-hot encoded column
    column_name = f"PaymentMethod_{payment_method}"
    if column_name in input_dict:
        input_dict[column_name] = 1

    input_df = pd.DataFrame([input_dict])

    prediction = model.predict(input_df)[0]

    if prediction == 1:
        st.error("Customer is likely to churn")
    else:
        st.success("Customer is likely to stay")