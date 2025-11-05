"""
Credit Card Fraud Detection - Streamlit Application
Deploy the fraud detection model using Streamlit
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
from pathlib import Path

# Page configuration
st.set_page_config(
    page_title="Credit Card Fraud Detection",
    page_icon="🔒",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
    <style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .prediction-box {
        padding: 2rem;
        border-radius: 10px;
        margin: 2rem 0;
    }
    .fraud {
        background-color: #ffebee;
        border: 2px solid #f44336;
    }
    .normal {
        background-color: #e8f5e9;
        border: 2px solid #4caf50;
    }
    .metric-container {
        background-color: #f5f5f5;
        padding: 1rem;
        border-radius: 5px;
        margin: 0.5rem 0;
    }
    </style>
    """, unsafe_allow_html=True)

@st.cache_resource
def load_model():
    """Load the trained model and scaler."""
    try:
        model_path = "models/isolation_forest_model.pkl"
        scaler_path = "models/scaler.pkl"
        feature_names_path = "models/feature_names.pkl"
        
        if not os.path.exists(model_path):
            st.error("Model not found! Please train the model first by running: python train_model.py")
            return None, None, None
        
        model = joblib.load(model_path)
        scaler = joblib.load(scaler_path)
        feature_names = joblib.load(feature_names_path)
        
        return model, scaler, feature_names
    except Exception as e:
        st.error(f"Error loading model: {str(e)}")
        return None, None, None

def predict_fraud(model, scaler, feature_names, transaction_data):
    """
    Predict if a transaction is fraudulent.
    
    Returns:
    - prediction: -1 (fraud) or 1 (normal)
    - fraud_score: Anomaly score (lower = more anomalous)
    """
    # Convert to numpy array and reshape
    transaction_array = np.array(transaction_data).reshape(1, -1)
    
    # Scale the features
    transaction_scaled = scaler.transform(transaction_array)
    
    # Predict
    prediction = model.predict(transaction_scaled)[0]
    fraud_score = model.score_samples(transaction_scaled)[0]
    
    return prediction, fraud_score

def predict_batch(model, scaler, feature_names, transactions_df):
    """
    Predict fraud for multiple transactions at once (vectorized for speed).
    
    Returns:
    - predictions: Array of -1 (fraud) or 1 (normal)
    - fraud_scores: Array of anomaly scores
    """
    # Extract features in correct order
    X = transactions_df[feature_names].values
    
    # Scale all features at once
    X_scaled = scaler.transform(X)
    
    # Predict all at once (much faster than loop)
    predictions = model.predict(X_scaled)
    fraud_scores = model.score_samples(X_scaled)
    
    return predictions, fraud_scores

def load_uploaded_file(uploaded_file):
    """Load the uploaded CSV file."""
    # Reset file pointer to beginning in case it was read before
    uploaded_file.seek(0)
    return pd.read_csv(uploaded_file)

def main():
    """Main Streamlit application."""
    
    # Header
    st.markdown('<h1 class="main-header">🔒 Credit Card Fraud Detection</h1>', unsafe_allow_html=True)
    st.markdown("---")
    
    # Load model
    model, scaler, feature_names = load_model()
    
    if model is None:
        st.stop()
    
    # Sidebar
    st.sidebar.title("📊 Navigation")
    page = st.sidebar.radio(
        "Choose a page:",
        ["Single Transaction", "Batch Upload", "About"]
    )
    
    if page == "Single Transaction":
        st.header("🔍 Single Transaction Analysis")
        st.markdown("Enter transaction details to detect fraud")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Transaction Features")
            
            # Create input fields for each feature
            transaction_inputs = {}
            
            # V1 to V14
            for i in range(1, 15):
                feature_name = f"V{i}"
                transaction_inputs[feature_name] = st.number_input(
                    f"{feature_name}",
                    value=0.0,
                    format="%.6f",
                    key=f"V{i}"
                )
            
            # Amount
            transaction_inputs['Amount'] = st.number_input(
                "Amount",
                min_value=0.0,
                value=0.0,
                format="%.2f",
                key="Amount"
            )
        
        with col2:
            st.subheader("Additional Features")
            
            # V15 to V28
            for i in range(15, 29):
                feature_name = f"V{i}"
                transaction_inputs[feature_name] = st.number_input(
                    f"{feature_name}",
                    value=0.0,
                    format="%.6f",
                    key=f"V{i}"
                )
        
        # Predict button
        st.markdown("---")
        if st.button("🔍 Predict Fraud", type="primary", use_container_width=True):
            # Prepare transaction data in correct order
            transaction_data = [transaction_inputs.get(feat, 0.0) for feat in feature_names]
            
            # Predict
            prediction, fraud_score = predict_fraud(model, scaler, feature_names, transaction_data)
            
            # Display results
            is_fraud = prediction == -1
            
            if is_fraud:
                st.markdown(
                    f'<div class="prediction-box fraud">'
                    f'<h2 style="color: #f44336;">⚠️ FRAUD DETECTED</h2>'
                    f'<p style="font-size: 1.2rem;">This transaction has been flagged as potentially fraudulent.</p>'
                    f'<p><strong>Anomaly Score:</strong> {fraud_score:.4f}</p>'
                    f'</div>',
                    unsafe_allow_html=True
                )
            else:
                st.markdown(
                    f'<div class="prediction-box normal">'
                    f'<h2 style="color: #4caf50;">✅ NORMAL TRANSACTION</h2>'
                    f'<p style="font-size: 1.2rem;">This transaction appears to be legitimate.</p>'
                    f'<p><strong>Anomaly Score:</strong> {fraud_score:.4f}</p>'
                    f'</div>',
                    unsafe_allow_html=True
                )
            
            # Show metrics
            st.subheader("📈 Prediction Details")
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.metric("Prediction", "Fraud" if is_fraud else "Normal")
            with col2:
                st.metric("Anomaly Score", f"{fraud_score:.4f}")
            with col3:
                fraud_probability = (1 - (fraud_score + 0.5)) * 100  # Convert to probability-like score
                st.metric("Fraud Risk", f"{max(0, min(100, fraud_probability)):.2f}%")
            
            # Interpretation
            st.info("""
            **Interpretation:**
            - **Anomaly Score**: Lower scores indicate higher likelihood of fraud
            - **Prediction**: -1 indicates fraud, 1 indicates normal transaction
            - **Fraud Risk**: Percentage indicating the risk level
            """)
    
    elif page == "Batch Upload":
        st.header("📁 Batch Transaction Analysis")
        st.markdown("Upload a CSV file with multiple transactions to analyze")
        
        uploaded_file = st.file_uploader(
            "Choose a CSV file",
            type=['csv'],
            help="CSV file should contain columns: V1, V2, ..., V28, Amount"
        )
        
        if uploaded_file is not None:
            try:
                # Read CSV (cached for performance)
                df = load_uploaded_file(uploaded_file)
                
                st.success(f"✅ File uploaded successfully! ({len(df)} transactions)")
                
                # Check if required columns exist
                required_cols = feature_names
                missing_cols = [col for col in required_cols if col not in df.columns]
                
                if missing_cols:
                    st.error(f"Missing required columns: {', '.join(missing_cols)}")
                    st.stop()
                
                # Display data preview
                st.subheader("📋 Data Preview")
                st.dataframe(df.head(10), use_container_width=True)
                
                # Process predictions
                if st.button("🔍 Analyze All Transactions", type="primary", use_container_width=True):
                    # Show processing status
                    with st.spinner(f"Processing {len(df)} transactions..."):
                        # Batch prediction (vectorized - much faster!)
                        predictions, fraud_scores = predict_batch(model, scaler, feature_names, df)
                    
                    # Convert predictions to labels
                    prediction_labels = np.where(predictions == -1, "Fraud", "Normal")
                    
                    # Add predictions to dataframe
                    df['Prediction'] = prediction_labels
                    df['Anomaly_Score'] = fraud_scores
                    df['Fraud_Risk_%'] = (1 - (fraud_scores + 0.5)) * 100
                    df['Fraud_Risk_%'] = df['Fraud_Risk_%'].clip(0, 100)
                    
                    # Results summary
                    fraud_count = (df['Prediction'] == 'Fraud').sum()
                    normal_count = (df['Prediction'] == 'Normal').sum()
                    
                    st.success("✅ Analysis completed!")
                    
                    # Display summary
                    col1, col2, col3, col4 = st.columns(4)
                    with col1:
                        st.metric("Total Transactions", len(df))
                    with col2:
                        st.metric("Normal", normal_count, delta=None)
                    with col3:
                        st.metric("Fraud Detected", fraud_count, delta=f"{fraud_count/len(df)*100:.2f}%")
                    with col4:
                        st.metric("Fraud Rate", f"{fraud_count/len(df)*100:.2f}%")
                    
                    # Display results with tabs
                    st.subheader("📊 Analysis Results")
                    
                    # Create tabs for different views
                    tab1, tab2, tab3 = st.tabs(["🔍 All Transactions", "⚠️ Fraud Transactions", "✅ Normal Transactions"])
                    
                    with tab1:
                        st.markdown(f"**Showing all {len(df)} transactions**")
                        st.dataframe(df, use_container_width=True, height=400)
                        
                        # Download all results
                        csv_all = df.to_csv(index=False)
                        st.download_button(
                            label="📥 Download All Results as CSV",
                            data=csv_all,
                            file_name="fraud_detection_results_all.csv",
                            mime="text/csv",
                            use_container_width=True,
                            key="download_all"
                        )
                    
                    with tab2:
                        # Filter fraud transactions
                        fraud_df = df[df['Prediction'] == 'Fraud'].copy()
                        
                        if len(fraud_df) > 0:
                            st.markdown(f"**⚠️ Found {len(fraud_df)} fraudulent transaction(s)**")
                            
                            # Display fraud transactions
                            st.dataframe(fraud_df, use_container_width=True, height=400)
                            
                            # Show fraud statistics
                            st.markdown("### 📈 Fraud Transaction Statistics")
                            fraud_col1, fraud_col2, fraud_col3 = st.columns(3)
                            with fraud_col1:
                                st.metric("Average Anomaly Score", f"{fraud_df['Anomaly_Score'].mean():.4f}")
                            with fraud_col2:
                                st.metric("Average Fraud Risk", f"{fraud_df['Fraud_Risk_%'].mean():.2f}%")
                            with fraud_col3:
                                if 'Amount' in fraud_df.columns:
                                    st.metric("Average Amount", f"${fraud_df['Amount'].mean():.2f}")
                                else:
                                    st.metric("Total Fraud Cases", len(fraud_df))
                            
                            # Download fraud results
                            csv_fraud = fraud_df.to_csv(index=False)
                            st.download_button(
                                label="📥 Download Fraud Transactions as CSV",
                                data=csv_fraud,
                                file_name="fraud_transactions.csv",
                                mime="text/csv",
                                use_container_width=True,
                                key="download_fraud"
                            )
                        else:
                            st.success("✅ No fraudulent transactions detected!")
                            st.info("All transactions appear to be normal.")
                    
                    with tab3:
                        # Filter normal transactions
                        normal_df = df[df['Prediction'] == 'Normal'].copy()
                        
                        st.markdown(f"**✅ Showing {len(normal_df)} normal transaction(s)**")
                        st.dataframe(normal_df, use_container_width=True, height=400)
                        
                        # Show normal transaction statistics
                        st.markdown("### 📈 Normal Transaction Statistics")
                        normal_col1, normal_col2, normal_col3 = st.columns(3)
                        with normal_col1:
                            st.metric("Average Anomaly Score", f"{normal_df['Anomaly_Score'].mean():.4f}")
                        with normal_col2:
                            st.metric("Average Fraud Risk", f"{normal_df['Fraud_Risk_%'].mean():.2f}%")
                        with normal_col3:
                            if 'Amount' in normal_df.columns:
                                st.metric("Average Amount", f"${normal_df['Amount'].mean():.2f}")
                            else:
                                st.metric("Total Normal Cases", len(normal_df))
                        
                        # Download normal results
                        csv_normal = normal_df.to_csv(index=False)
                        st.download_button(
                            label="📥 Download Normal Transactions as CSV",
                            data=csv_normal,
                            file_name="normal_transactions.csv",
                            mime="text/csv",
                            use_container_width=True,
                            key="download_normal"
                        )
            
            except Exception as e:
                st.error(f"Error processing file: {str(e)}")
    
    elif page == "About":
        st.header("📖 About This Project")
        
        st.markdown("""
        ### Credit Card Fraud Detection using Unsupervised Machine Learning
        
        This application uses **Isolation Forest**, an unsupervised machine learning algorithm, 
        to detect fraudulent credit card transactions.
        
        #### How It Works
        
        1. **Isolation Forest**: An ensemble learning method that isolates anomalies by randomly 
           selecting features and splitting values to partition data points.
        
        2. **Unsupervised Learning**: The model learns patterns from normal transactions without 
           requiring labeled fraud data.
        
        3. **Anomaly Detection**: Transactions that deviate significantly from normal patterns 
           are flagged as potential fraud.
        
        #### Features
        
        - 🔍 **Single Transaction Analysis**: Analyze individual transactions in real-time
        - 📁 **Batch Processing**: Upload CSV files to analyze multiple transactions
        - 📊 **Detailed Results**: View anomaly scores and fraud risk percentages
        - 📥 **Export Results**: Download analysis results as CSV
        
        #### Model Details
        
        - **Algorithm**: Isolation Forest
        - **Contamination Rate**: 3% (expected fraud rate)
        - **Features**: 28 Principal Component features (V1-V28) + Transaction Amount
        
        #### Usage
        
        1. Train the model by running: `python train_model.py`
        2. Launch the Streamlit app: `streamlit run app.py`
        3. Enter transaction details or upload a CSV file
        4. Review the fraud detection results
        
        #### Note
        
        This is a demonstration project. For production use, ensure you:
        - Use real transaction data for training
        - Regularly retrain the model with new data
        - Validate model performance with proper evaluation metrics
        - Implement proper security measures
        """)
        
        st.markdown("---")
        st.markdown("**Built with:** Streamlit, Scikit-learn, Pandas, NumPy")

if __name__ == "__main__":
    main()

