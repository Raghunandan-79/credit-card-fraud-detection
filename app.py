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
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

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
            return None, None, None
        
        model = joblib.load(model_path)
        scaler = joblib.load(scaler_path)
        feature_names = joblib.load(feature_names_path)
        
        return model, scaler, feature_names
    except Exception as e:
        return None, None, None

def load_training_data(data_path=None):
    """Load credit card transaction data for training."""
    if data_path and os.path.exists(data_path):
        return pd.read_csv(data_path)
    else:
        # Generate synthetic data for demonstration
        np.random.seed(42)
        n_samples = 10000
        
        # Normal transactions (inliers)
        n_normal = int(0.97 * n_samples)
        normal_data = {
            'Time': np.random.uniform(0, 172792, n_normal),
            'V1': np.random.normal(0, 1, n_normal),
            'V2': np.random.normal(0, 1, n_normal),
            'V3': np.random.normal(0, 1, n_normal),
            'V4': np.random.normal(0, 1, n_normal),
            'V5': np.random.normal(0, 1, n_normal),
            'V6': np.random.normal(0, 1, n_normal),
            'V7': np.random.normal(0, 1, n_normal),
            'V8': np.random.normal(0, 1, n_normal),
            'V9': np.random.normal(0, 1, n_normal),
            'V10': np.random.normal(0, 1, n_normal),
            'V11': np.random.normal(0, 1, n_normal),
            'V12': np.random.normal(0, 1, n_normal),
            'V13': np.random.normal(0, 1, n_normal),
            'V14': np.random.normal(0, 1, n_normal),
            'V15': np.random.normal(0, 1, n_normal),
            'V16': np.random.normal(0, 1, n_normal),
            'V17': np.random.normal(0, 1, n_normal),
            'V18': np.random.normal(0, 1, n_normal),
            'V19': np.random.normal(0, 1, n_normal),
            'V20': np.random.normal(0, 1, n_normal),
            'V21': np.random.normal(0, 1, n_normal),
            'V22': np.random.normal(0, 1, n_normal),
            'V23': np.random.normal(0, 1, n_normal),
            'V24': np.random.normal(0, 1, n_normal),
            'V25': np.random.normal(0, 1, n_normal),
            'V26': np.random.normal(0, 1, n_normal),
            'V27': np.random.normal(0, 1, n_normal),
            'V28': np.random.normal(0, 1, n_normal),
            'Amount': np.random.exponential(88, n_normal)
        }
        
        # Fraudulent transactions (outliers)
        n_fraud = n_samples - n_normal
        fraud_data = {
            'Time': np.random.uniform(0, 172792, n_fraud),
            'V1': np.random.normal(2, 2, n_fraud),
            'V2': np.random.normal(-2, 2, n_fraud),
            'V3': np.random.normal(1.5, 2, n_fraud),
            'V4': np.random.normal(-1.5, 2, n_fraud),
            'V5': np.random.normal(2, 2, n_fraud),
            'V6': np.random.normal(-2, 2, n_fraud),
            'V7': np.random.normal(1.5, 2, n_fraud),
            'V8': np.random.normal(-1.5, 2, n_fraud),
            'V9': np.random.normal(2, 2, n_fraud),
            'V10': np.random.normal(-2, 2, n_fraud),
            'V11': np.random.normal(1.5, 2, n_fraud),
            'V12': np.random.normal(-1.5, 2, n_fraud),
            'V13': np.random.normal(2, 2, n_fraud),
            'V14': np.random.normal(-2, 2, n_fraud),
            'V15': np.random.normal(1.5, 2, n_fraud),
            'V16': np.random.normal(-1.5, 2, n_fraud),
            'V17': np.random.normal(2, 2, n_fraud),
            'V18': np.random.normal(-2, 2, n_fraud),
            'V19': np.random.normal(1.5, 2, n_fraud),
            'V20': np.random.normal(-1.5, 2, n_fraud),
            'V21': np.random.normal(2, 2, n_fraud),
            'V22': np.random.normal(-2, 2, n_fraud),
            'V23': np.random.normal(1.5, 2, n_fraud),
            'V24': np.random.normal(-1.5, 2, n_fraud),
            'V25': np.random.normal(2, 2, n_fraud),
            'V26': np.random.normal(-2, 2, n_fraud),
            'V27': np.random.normal(1.5, 2, n_fraud),
            'V28': np.random.normal(-1.5, 2, n_fraud),
            'Amount': np.random.exponential(200, n_fraud)
        }
        
        df_normal = pd.DataFrame(normal_data)
        df_fraud = pd.DataFrame(fraud_data)
        df = pd.concat([df_normal, df_fraud], ignore_index=True)
        df = df.sample(frac=1, random_state=42).reset_index(drop=True)
        
        return df

def train_model_function(df, contamination=0.03, n_estimators=100):
    """Train the Isolation Forest model."""
    # Remove Time column
    if 'Time' in df.columns:
        df = df.drop('Time', axis=1)
    
    # Separate labels if available
    y = None
    if 'Class' in df.columns:
        y = df['Class']
        df = df.drop('Class', axis=1)
    
    # Scale features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df)
    
    # Split if labels available
    if y is not None:
        X_train, X_test, y_train, y_test = train_test_split(
            X_scaled, y, test_size=0.2, random_state=42, stratify=y
        )
    else:
        X_train = X_scaled
        X_test = None
        y_test = None
    
    # Train model
    model = IsolationForest(
        contamination=contamination,
        random_state=42,
        n_estimators=n_estimators,
        max_samples='auto'
    )
    model.fit(X_train)
    
    # Get feature names
    feature_names = [col for col in df.columns]
    
    # Evaluate if labels available
    results = {}
    if X_test is not None and y_test is not None:
        predictions = model.predict(X_test)
        fraud_predictions = (predictions == -1).astype(int)
        results['accuracy'] = accuracy_score(y_test, fraud_predictions)
        results['confusion_matrix'] = confusion_matrix(y_test, fraud_predictions)
        results['classification_report'] = classification_report(y_test, fraud_predictions, 
                                                                 target_names=['Normal', 'Fraud'], 
                                                                 output_dict=True)
    
    return model, scaler, feature_names, results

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
    
    # Sidebar
    st.sidebar.title("📊 Navigation")
    
    # Check if model exists
    if model is None:
        st.sidebar.warning("⚠️ Model not trained yet!")
        page = st.sidebar.radio(
            "Choose a page:",
            ["Train Model", "About"]
        )
    else:
        page = st.sidebar.radio(
            "Choose a page:",
            ["Single Transaction", "Batch Upload", "Train Model", "About"]
        )
    
    if page == "Single Transaction":
        if model is None:
            st.error("❌ Model not trained! Please train the model first from the 'Train Model' page.")
            st.stop()
        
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
        if model is None:
            st.error("❌ Model not trained! Please train the model first from the 'Train Model' page.")
            st.stop()
        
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
    
    elif page == "Train Model":
        st.header("🤖 Train Model")
        st.markdown("Train the Isolation Forest model for fraud detection")
        
        # Data source selection
        st.subheader("📊 Data Source")
        data_source = st.radio(
            "Choose data source:",
            ["Use Synthetic Data (Generated)", "Upload CSV File"],
            help="Synthetic data will be generated automatically, or upload your own CSV file"
        )
        
        df = None
        
        if data_source == "Upload CSV File":
            uploaded_file = st.file_uploader(
                "Upload your credit card transaction data (CSV)",
                type=['csv'],
                help="CSV file should contain columns: V1, V2, ..., V28, Amount (and optionally Time, Class)"
            )
            
            if uploaded_file is not None:
                try:
                    df = pd.read_csv(uploaded_file)
                    st.success(f"✅ File loaded successfully! ({len(df)} rows, {len(df.columns)} columns)")
                    st.dataframe(df.head(10), use_container_width=True)
                except Exception as e:
                    st.error(f"Error loading file: {str(e)}")
        
        # Model parameters
        st.subheader("⚙️ Model Parameters")
        col1, col2 = st.columns(2)
        with col1:
            contamination = st.slider(
                "Contamination Rate (Expected Fraud %)",
                min_value=0.01,
                max_value=0.20,
                value=0.03,
                step=0.01,
                help="Expected proportion of outliers/fraud in the data"
            )
        with col2:
            n_estimators = st.slider(
                "Number of Estimators",
                min_value=50,
                max_value=500,
                value=100,
                step=50,
                help="Number of trees in the Isolation Forest"
            )
        
        # Train button
        st.markdown("---")
        
        # Check if we have data or should use synthetic
        if data_source == "Use Synthetic Data (Generated)":
            df = load_training_data()
            st.info("💡 Synthetic data will be generated when you click 'Train Model'")
        
        if df is not None or data_source == "Use Synthetic Data (Generated)":
            if st.button("🚀 Train Model", type="primary", use_container_width=True):
                with st.spinner("Training model... This may take a few moments."):
                    try:
                        # Load data if using synthetic
                        if data_source == "Use Synthetic Data (Generated)":
                            df = load_training_data()
                            st.info(f"📊 Generated {len(df)} synthetic transactions for training")
                        
                        # Train model
                        model, scaler, feature_names, results = train_model_function(
                            df, 
                            contamination=contamination,
                            n_estimators=n_estimators
                        )
                        
                        # Save model
                        os.makedirs("models", exist_ok=True)
                        model_path = "models/isolation_forest_model.pkl"
                        scaler_path = "models/scaler.pkl"
                        feature_names_path = "models/feature_names.pkl"
                        
                        joblib.dump(model, model_path)
                        joblib.dump(scaler, scaler_path)
                        joblib.dump(feature_names, feature_names_path)
                        
                        st.success("✅ Model trained and saved successfully!")
                        
                        # Clear cache to reload model
                        load_model.clear()
                        
                        # Show results
                        st.subheader("📈 Training Results")
                        st.markdown(f"**Dataset Size:** {len(df)} transactions")
                        st.markdown(f"**Features Used:** {len(feature_names)} features")
                        st.markdown(f"**Contamination Rate:** {contamination*100:.1f}%")
                        
                        if results:
                            st.markdown("### Model Evaluation")
                            col1, col2 = st.columns(2)
                            with col1:
                                st.metric("Accuracy", f"{results['accuracy']:.4f}")
                            with col2:
                                cm = results['confusion_matrix']
                                st.markdown("**Confusion Matrix:**")
                                st.write(pd.DataFrame(
                                    cm,
                                    index=['Normal (Actual)', 'Fraud (Actual)'],
                                    columns=['Normal (Predicted)', 'Fraud (Predicted)']
                                ))
                            
                            st.markdown("**Classification Report:**")
                            report_df = pd.DataFrame(results['classification_report']).transpose()
                            st.dataframe(report_df, use_container_width=True)
                        
                        st.info("🔄 Please refresh the page or navigate to other sections to use the trained model.")
                        
                    except Exception as e:
                        st.error(f"❌ Error during training: {str(e)}")
                        st.exception(e)
        else:
            st.warning("⚠️ Please upload a CSV file to continue training.")
    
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

