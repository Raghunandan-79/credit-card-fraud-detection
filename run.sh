#!/bin/bash

# Credit Card Fraud Detection - Quick Start Script

echo "=========================================="
echo "Credit Card Fraud Detection - Setup"
echo "=========================================="
echo ""

# Check if Python is installed
if ! command -v python3 &> /dev/null; then
    echo "❌ Python 3 is not installed. Please install Python 3.8 or higher."
    exit 1
fi

echo "✅ Python found: $(python3 --version)"
echo ""

# Install dependencies
echo "📦 Installing dependencies..."
pip install -r requirements.txt

if [ $? -ne 0 ]; then
    echo "❌ Failed to install dependencies"
    exit 1
fi

echo "✅ Dependencies installed successfully"
echo ""

# Train model
echo "🤖 Training the model..."
python3 train_model.py

if [ $? -ne 0 ]; then
    echo "❌ Model training failed"
    exit 1
fi

echo ""
echo "✅ Setup completed successfully!"
echo ""
echo "=========================================="
echo "To start the Streamlit app, run:"
echo "  streamlit run app.py"
echo "=========================================="

