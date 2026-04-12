import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

@st.cache_resource 
def load_assets():
    base_path = os.path.dirname(__file__)
    model = joblib.load(os.path.join(base_path, 'housePrice.joblib'))
    scaler = joblib.load(os.path.join(base_path, 'scaler.pkl'))
    return model, scaler

model, scaler = load_assets()

st.set_page_config(page_title="House Price Predictor", page_icon="🏠")
st.title("🏠 House Price Prediction Dashboard")

uploaded_file = st.file_uploader("Upload House Features (CSV)", type=["csv"])

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
    
    # (Preprocessing)
    X = df.copy()
    
    if 'Price' in X.columns:
        X = X.drop(columns=['Price'])
    
    X['Condition'] = X['Condition'].str.strip() if 'Condition' in X.columns else None
    X['Location'] = X['Location'].str.strip() if 'Location' in X.columns else None

    # الـ Feature Engineering
    X['Age_of_House'] = 2026 - X['YearBuilt']
    X['Rooms'] = X['Bedrooms'] + X['Bathrooms']
    X['Bathrooms_per_Bedroom'] = X['Bathrooms'] / X['Bedrooms'].replace(0, 1)
    
    condition_mapping = {'Poor': 1, 'Fair': 2, 'Good': 3, 'Excellent': 4}
    X['Condition_Score'] = X['Condition'].map(condition_mapping).fillna(2) # fillna كأمان
    
    location_mapping = {'Rural': 0, 'Suburban': 1, 'Urban': 2, 'Downtown': 3}
    X['Location_Score'] = X['Location'].map(location_mapping).fillna(1)
    
    X["Garage"] = X["Garage"].map({"No": 0, "Yes": 1}).fillna(0)
    
    cols_to_drop = [ 'Condition', 'Location']
    X = X.drop(columns=[c for c in cols_to_drop if c in X.columns])

    if st.button("🚀 Predict House Prices"):
        try:
            X_final = X.fillna(0) 
            
            scaled_data = scaler.transform(X_final)
            predictions = model.predict(scaled_data)
            predictions = np.expm1(predictions)
            
            st.divider()
            avg_price = np.mean(predictions)
            st.metric("Average Predicted Price", f"${avg_price:,.2f}")
            
            result_df = df.copy()
            result_df['Predicted_Price'] = predictions
            st.dataframe(result_df.style.highlight_max(axis=0, subset=['Predicted_Price']))
            
            csv = result_df.to_csv(index=False).encode('utf-8')
            st.download_button(" Download Results", csv, "predictions.csv", "text/csv")

        except Exception as e:
            st.error(f"Prediction Error: {e}")
            st.info("Check if CSV columns match your training features.")
else:
    st.info("ℹPlease upload a CSV file to start predicting.")