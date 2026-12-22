import os
import streamlit as st
from llm import retention_advice
from model import CATEGORIES, explain, load, predict

st.title("Customer Churn Prediction")
net, ckpt = st.cache_resource(load)()

customer = {
    "Age": st.number_input("Age", 18, 100, 40),
    "Gender": st.selectbox("Gender", CATEGORIES["Gender"]),
    "Tenure": st.number_input("Tenure (months)", 0, 100, 12),
    "MonthlyCharges": st.number_input("Monthly Charges", 0.0, value=70.0),
    "Contract": st.selectbox("Contract", CATEGORIES["Contract"]),
    "PaymentMethod": st.selectbox("Payment Method", CATEGORIES["PaymentMethod"]),
    "TotalCharges": st.number_input("Total Charges", 0.0, value=840.0),
}

if st.button("Predict"):
    probability = predict(net, ckpt, customer)
    st.session_state.result = (customer, probability, explain(net, ckpt, customer))

if "result" in st.session_state:
    who, probability, effects = st.session_state.result
    st.metric("Churn probability", f"{probability:.1%}")
    (st.error if probability > 0.5 else st.success)(
        "Customer is likely to churn" if probability > 0.5 else "Customer is likely to stay")
    st.subheader("What is driving this")
    st.bar_chart({name: value for name, value in effects})

    key = os.getenv("GROQ_API_KEY") or st.text_input("Groq API key", type="password")
    if st.button("Explain and suggest retention plan", disabled=not key):
        try:
            with st.spinner("Asking the LLM..."):
                st.markdown(retention_advice(who, probability, effects, key))
        except Exception as e:
            st.error(f"LLM request failed: {e}")
