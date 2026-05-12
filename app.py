import streamlit as st
import pandas as pd
import joblib
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# ==========================================
# 1. PAGE CONFIG & STYLING
# ==========================================
st.set_page_config(page_title="SecureNet Corp | AI-IDS", layout="wide")

# Custom CSS to match the 'Sample Screens' look
st.markdown("""
    <style>
    .main { background-color: #f5f7f9; }
    .stButton>button { width: 100%; background-color: #007bff; color: white; }
    </style>
    """, unsafe_allow_html=True)

# ==========================================
# 2. LOAD ASSETS (Model, Scaler, Columns)
# ==========================================
@st.cache_resource
def load_assets():
    model = joblib.load('ids_model.pkl')
    scaler = joblib.load('scaler.pkl')
    # Load columns to ensure the UI matches the model's expectations
    cols = joblib.load('model_columns.pkl')
    return model, scaler, cols

try:
    model, scaler, model_cols = load_assets()
except Exception as e:
    st.error(f"Error loading files: {e}. Ensure .pkl files are in the same folder!")
    st.stop()

# ==========================================
# 3. SIDEBAR NAVIGATION
# ==========================================
st.sidebar.image("https://img.icons8.com/fluency/96/shield.png", width=100)
st.sidebar.title("SecureNet Corp")
st.sidebar.write("Project: CLO4 AI-IDS")
menu = st.sidebar.radio("Navigation", ["Dashboard", "Predictions", "Visualizations"])

# ==========================================
# 4. DASHBOARD PAGE (Executive Summary)
# ==========================================
if menu == "Dashboard":
    st.title("🛡️ Intrusion Detection System Dashboard")
    st.write("Welcome, Security Analyst. This tool uses Machine Learning to classify network traffic in real-time.") 
    
    # KPIs (Key Performance Indicators)
    col1, col2, col3 = st.columns(3)
    col1.metric("System Status", "Active", delta="Proactive")
    col2.metric("Model Accuracy", "99.8%", delta="RF Model")
    col3.metric("Threat Level", "Monitoring", delta="-2% vs yesterday")
    
    st.image("class_distribution.png", caption="Historical Traffic Distribution (Normal vs Attack)")

# ==========================================
# 5. PREDICTIONS PAGE (The Core Tool)
# ==========================================
elif menu == "Predictions":
    st.title("🔍 Real-Time Threat Analysis") 
    
    tab1, tab2 = st.tabs(["Manual Input", "Batch Upload (CSV)"])
    
    with tab1:
        st.subheader("Analyze Single Connection")
        # Create a grid of inputs for the first few features
        # We use a loop to create inputs for all features the model expects
        input_values = []
        cols_per_row = 3
        for i in range(0, len(model_cols), cols_per_row):
            row_cols = st.columns(cols_per_row)
            for j, col_name in enumerate(model_cols[i:i+cols_per_row]):
                val = row_cols[j].number_input(f"{col_name}", value=0.0)
                input_values.append(val)
        
        if st.button("PREDICT THREAT"):
            features = np.array([input_values])
            scaled_features = scaler.transform(features)
            prediction = model.predict(scaled_features)
            
            if prediction[0] == 1:
                st.error("### ⚠️ Result: MALICIOUS ACTIVITY DETECTED")
                st.warning("Action Required: Firewall block recommended.")
            else:
                st.success("### ✅ Result: NORMAL TRAFFIC")

    with tab2:
        st.subheader("Upload Network Logs")
        uploaded_file = st.file_uploader("Choose a CSV file", type="csv")
        if uploaded_file:
            df_upload = pd.read_csv(uploaded_file)
            st.write("Preview of Uploaded Data:", df_upload.head())
            
            if st.button("Run Batch Detection"):
                # Ensure we only use columns the model knows
                df_filtered = df_upload[model_cols]
                scaled_batch = scaler.transform(df_filtered)
                results = model.predict(scaled_batch)
                
                df_upload['Prediction'] = ["Malicious" if r == 1 else "Normal" for r in results]
                st.dataframe(df_upload)
                
                # Summary of batch
                malicious_count = (results == 1).sum()
                st.write(f"Analysis Complete: Found {malicious_count} potential threats.")

# ==========================================
# 6. VISUALIZATIONS PAGE (Security Evidence)
# ==========================================
elif menu == "Visualizations":
    st.title("📊 Solution Validation Metrics") 
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Confusion Matrix")
        st.image("confusion_matrix.png", use_column_width=True)
        st.info("High Recall is crucial to avoid missing real attacks.") 
        
    with col2:
        st.subheader("Feature Importance")
        st.image("feature_importance.png", use_column_width=True)
        st.write("Top indicators identified by the Random Forest model.") 