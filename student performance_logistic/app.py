import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

@st.cache_resource 
def load_model():
    base_path = os.path.dirname(__file__)
    model = joblib.load(os.path.join(base_path, 'studentPerformanc.joblib'))
    return model

model = load_model()

st.title("Student Performance Prediction")

uploaded_file = st.file_uploader("StudentPerformance", type=["csv"])

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)

    

    X = df.copy()
    if 'Performance Index' in X.columns:
        X = X.drop(columns=['Performance Index'])
    X["Extracurricular Activities"]=X["Extracurricular Activities"].map( {
    "Yes":1,
    "No":0
} )
    X = X.fillna(0)

    
    if st.button("Predict Performance"):
        try:
            predictions = model.predict(X)
            
            df['Prediction'] = ["Pass" if p == 1 else "Fail" for p in predictions]
            
            st.success("Done!")
            st.dataframe(df)
            
        except Exception as e:
            st.error(f"Error: {e}")
           