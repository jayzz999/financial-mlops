# 📈 End-to-End MLOps Pipeline for Stock Forecasting

Complete MLOps pipeline featuring LSTM model training, MLflow experiment tracking, and Docker containerization for reproducible stock price predictions.

## 🎯 Features

- **LSTM Neural Network**: Deep learning model for time series forecasting
- **MLflow Integration**: Complete experiment tracking and model versioning
- **Docker Deployment**: Containerized for reproducibility
- **Interactive Dashboard**: Streamlit UI for predictions and visualization
- **Automated Pipeline**: End-to-end workflow from data to deployment

## 🏗️ Architecture
```
Data Collection → Preprocessing → LSTM Training → MLflow Tracking → 
Docker Container → Prediction API → Streamlit Dashboard
```

## 📁 Project Structure
```
financial-mlops/
├── src/
│   ├── download_data.py    # Data collection from Yahoo Finance
│   ├── preprocess.py        # Data preprocessing & sequence generation
│   ├── train.py             # LSTM model training with MLflow
│   └── predict.py           # Inference with latest model
├── data/                    # Stock price data
├── models/                  # Saved models
├── mlruns/                  # MLflow experiment tracking
├── notebooks/               # Jupyter notebooks for exploration
├── app.py                   # Streamlit dashboard
├── Dockerfile               # Docker configuration
├── requirements.txt
└── README.md
```

## 🚀 Quick Start

### 1. Installation
```bash
# Clone repository
git clone https://github.com/yourusername/financial-mlops.git
cd financial-mlops

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Download Data
```bash
python src/download_data.py
```

### 3. Train Model
```bash
python src/train.py
```

This will:
- Load and preprocess stock data
- Train LSTM model
- Log experiments to MLflow
- Save model artifacts

### 4. View MLflow UI
```bash
mlflow ui
```

Visit `http://localhost:5000` to see experiment tracking.

### 5. Run Dashboard
```bash
streamlit run app.py
```

Visit `http://localhost:8501` for interactive predictions.

### 6. Docker Deployment
```bash
# Build image
docker build -t stock-forecasting .

# Run MLflow UI
docker run -p 5000:5000 stock-forecasting

# Run Streamlit (modify Dockerfile CMD)
docker run -p 8501:8501 stock-forecasting streamlit run app.py
```

## 🧠 Model Details

**Architecture:**
- Input: 60-day price sequences
- LSTM Layer 1: 50 units with return sequences
- LSTM Layer 2: 50 units
- Dense Output: 1 unit (next day price)
- Loss: Mean Squared Error
- Optimizer: Adam

**Training:**
- Epochs: 10
- Batch size: 32
- Validation split: 20%
- Data: MinMax scaled (0-1)

## 📊 MLflow Tracking

The pipeline tracks:
- **Parameters**: sequence length, optimizer, epochs
- **Metrics**: training loss, validation loss
- **Artifacts**: trained model, preprocessing scaler
- **Models**: Versioned TensorFlow models

## 🐳 Docker
```dockerfile
FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
CMD ["mlflow", "ui", "--host", "0.0.0.0", "--port", "5000"]
```

## 🔮 Making Predictions
```python
from src.predict import get_latest_model, predict_next_day
from src.preprocess import load_data, preprocess_lstm

# Load model
model, run_id = get_latest_model()

# Prepare data
df = load_data()
X, y, scaler = preprocess_lstm(df)

# Predict
next_price = predict_next_day(model, scaler, X)
print(f"Predicted: ${next_price:.2f}")
```

## 📈 Results

- Successfully predicts short-term stock price movements
- MLflow tracking enables experiment comparison
- Docker ensures reproducible deployments
- Streamlit provides user-friendly interface

## 🛠️ Technologies

- **Python 3.11**
- **TensorFlow/Keras**: Deep learning framework
- **MLflow**: Experiment tracking & model registry
- **Docker**: Containerization
- **Streamlit**: Interactive dashboard
- **yfinance**: Real-time stock data
- **scikit-learn**: Data preprocessing

## 🔄 CI/CD Integration

The pipeline is ready for:
- Automated retraining on new data
- Model performance monitoring
- A/B testing different architectures
- Automated deployment to production

## 📝 Future Enhancements

- [ ] Multi-stock portfolio predictions
- [ ] Hyperparameter optimization (Optuna)
- [ ] Model performance alerts
- [ ] REST API with FastAPI
- [ ] Kubernetes deployment
- [ ] Real-time streaming predictions

## 📄 License

MIT

## 🙏 Acknowledgments

Built with MLflow, TensorFlow, and Docker for reproducible ML pipelines.

## Deployment

**Local Development**: Full MLflow tracking with experiment logging
**Cloud Deployment**: Simplified model that trains on-demand for demonstration

The cloud version demonstrates the MLOps architecture without requiring 
pre-trained artifacts, making it easier to deploy and demo.
