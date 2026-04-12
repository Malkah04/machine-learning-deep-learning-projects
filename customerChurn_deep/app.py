import streamlit as st
import pandas as pd
import numpy as np
import joblib
from tensorflow.keras.models import load_model


@st.cache_resource 
def load_assets():
    model = load_model('churn.h5')
    scaler = joblib.load('scaler.pkl')
    return model, scaler

model, scaler = load_assets()

st.title(" Model Prediction Dashboard")

uploaded_file = st.file_uploader("Churn_Modelling", type=["csv"])

if uploaded_file:
    df = pd.read_csv(uploaded_file)
    
    scaled_data = scaler.transform(df)
    
if st.button("Predict"):
        prediction = model.predict(scaled_data)
        
        result = (prediction > 0.5).astype(int)
        
        total = len(result)
        churned = sum(result)[0]
        stayed = total - churned
        
        col1, col2, col3 = st.columns(3)
        col1.metric("Total Customers", total)
        col2.metric("Likely to Churn", churned, delta=f"{churned/total*100:.1f}%", delta_color="inverse")
        col3.metric("Safe Customers", stayed)
        labels = ["Safe (Staying)" if r == 0 else "Warning (Likely to Churn)" for r in result]
    
        for i, label in enumerate(labels):
            if "Warning" in label:
                st.error(f"Customer {i+1}: {label}")
            else:
                st.success(f"Customer {i+1}: {label}")
            
       
    