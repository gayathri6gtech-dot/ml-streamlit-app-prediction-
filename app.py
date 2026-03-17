import joblib
import streamlit as st
from pyexpat import features

model=joblib.load("model.pkl")
st.title("My First ML Prediction App")
features=[]
for i in range(10):
    value=st.number_input(f"Feature {i+1}", value=0.0)
    features.append(value)
if st.button("Predict"):
    prediction=model.predict([features])
    st.subheader("Prediction Result")
    if prediction[0]==1:
        st.success("Positive Prediction")
    else:
        st.error("Negative Prediction")


