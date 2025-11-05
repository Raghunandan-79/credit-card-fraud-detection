# Credit Card Fraud Detection

A machine learning project that employs **unsupervised learning** to identify fraudulent credit card transactions. The project uses Isolation Forest algorithm for anomaly detection and is deployed using Streamlit.

## 🎯 Features

- **Unsupervised Learning**: Uses Isolation Forest algorithm to detect anomalies without labeled data
- **Single Transaction Analysis**: Analyze individual transactions in real-time
- **Batch Processing**: Upload CSV files to analyze multiple transactions at once
- **Interactive Web Interface**: Beautiful Streamlit-based UI for easy interaction
- **Detailed Results**: View anomaly scores, fraud risk percentages, and predictions
- **Export Capabilities**: Download analysis results as CSV files

## 🚀 Quick Start

### Prerequisites

- Python 3.8 or higher
- pip (Python package installer)

### Installation

1. **Clone or navigate to the project directory:**
   ```bash
   cd fraud-detection
   ```

2. **Install required dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Train the model:**
   ```bash
   python train_model.py
   ```
   
   This will:
   - Generate synthetic data if no data file is provided (or use your data if available)
   - Train the Isolation Forest model
   - Save the model, scaler, and feature names to the `models/` directory

4. **Launch the Streamlit app:**
   ```bash
   streamlit run app.py
   ```
   
   The app will open in your default web browser automatically.

## 📁 Project Structure

```
fraud-detection/
│
├── app.py                 # Streamlit application
├── train_model.py         # Model training script
├── requirements.txt       # Python dependencies
├── README.md             # Project documentation
│
├── models/               # Saved models (created after training)
│   ├── isolation_forest_model.pkl
│   ├── scaler.pkl
│   └── feature_names.pkl
│
└── data/                 # Data directory (optional)
    └── creditcard.csv    # Your transaction data (if available)
```

## 🔧 How It Works

### Model Training

The `train_model.py` script:

1. **Loads Data**: Either from a CSV file at `data/creditcard.csv` or generates synthetic data
2. **Preprocesses Data**: Standardizes features using StandardScaler
3. **Trains Model**: Uses Isolation Forest with 3% contamination rate (expected fraud rate)
4. **Saves Model**: Stores the trained model, scaler, and feature names for later use

### Streamlit Application

The `app.py` provides three main pages:

1. **Single Transaction**: Enter transaction features manually for real-time analysis
2. **Batch Upload**: Upload a CSV file with multiple transactions for batch processing
3. **About**: Project documentation and information

## 📊 Using Your Own Data

To use your own credit card transaction data:

1. Place your CSV file in the `data/` directory as `creditcard.csv`
2. Ensure your CSV has the following columns:
   - `V1`, `V2`, `V3`, ..., `V28` (28 principal component features)
   - `Amount` (transaction amount)
   - Optional: `Time` (will be ignored)
   - Optional: `Class` (for evaluation, 0=normal, 1=fraud)

3. Modify the `data_path` in `train_model.py` if your file has a different name or location

4. Run the training script:
   ```bash
   python train_model.py
   ```

## 🎨 Application Features

### Single Transaction Analysis

- Input fields for all 28 V features (V1-V28) and Amount
- Real-time fraud prediction
- Visual indicators for fraud vs normal transactions
- Anomaly score and fraud risk percentage

### Batch Upload

- Upload CSV files with multiple transactions
- Automatic processing of all transactions
- Summary statistics (total, normal, fraud count, fraud rate)
- Downloadable results with predictions and scores

## 🔍 Model Details

- **Algorithm**: Isolation Forest
- **Type**: Unsupervised Anomaly Detection
- **Contamination**: 3% (configurable in `train_model.py`)
- **Features**: 28 Principal Components (V1-V28) + Transaction Amount
- **Output**: 
  - Prediction: -1 (Fraud) or 1 (Normal)
  - Anomaly Score: Lower scores indicate higher likelihood of fraud

## 📝 Example Usage

### Training with Custom Data

```python
# In train_model.py, modify the data_path:
data_path = "data/your_creditcard_data.csv"
df = load_data(data_path)
```

### Running the Application

```bash
# Terminal 1: Train the model
python train_model.py

# Terminal 2: Run the Streamlit app
streamlit run app.py
```

## 🛠️ Customization

### Adjusting Contamination Rate

In `train_model.py`, modify the contamination parameter:

```python
contamination = 0.05  # Change to 5% if you expect 5% fraud rate
```

### Changing Model Parameters

Modify the Isolation Forest parameters in `train_model.py`:

```python
model = IsolationForest(
    contamination=contamination,
    random_state=42,
    n_estimators=200,  # Increase for better performance (slower)
    max_samples='auto'  # Or specify a number
)
```

## ⚠️ Important Notes

1. **Data Privacy**: This is a demonstration project. Ensure compliance with data privacy regulations when handling real transaction data.

2. **Model Performance**: The model's performance depends on the quality and representativeness of your training data.

3. **Regular Retraining**: For production use, regularly retrain the model with new data to maintain accuracy.

4. **Evaluation**: If you have labeled data (with Class column), the training script will automatically evaluate the model performance.

## 📚 Dependencies

- `streamlit`: Web application framework
- `pandas`: Data manipulation and analysis
- `numpy`: Numerical computing
- `scikit-learn`: Machine learning library
- `joblib`: Model serialization

## 🤝 Contributing

Feel free to fork this project and submit pull requests for any improvements.

## 📄 License

This project is open source and available for educational purposes.

## 🔗 Resources

- [Isolation Forest Documentation](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.IsolationForest.html)
- [Streamlit Documentation](https://docs.streamlit.io/)
- [Scikit-learn Documentation](https://scikit-learn.org/stable/)

---

**Built with ❤️ using Streamlit and Scikit-learn**

# credit-card-fraud-detection
