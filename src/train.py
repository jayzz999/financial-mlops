import mlflow
import mlflow.sklearn
from sklearn.ensemble import GradientBoostingRegressor
from preprocess import load_data, preprocess_lstm
import joblib

print("Loading data...")
df = load_data()
X, y, scaler = preprocess_lstm(df)

# Flatten X for sklearn (it expects 2D)
X_flat = X.reshape(X.shape[0], -1)

print(f"Data shape: X={X_flat.shape}, y={y.shape}")
print("Training model...")

# Use fast sklearn model instead of LSTM
model = GradientBoostingRegressor(
    n_estimators=50,  # Small number for speed
    max_depth=3,
    learning_rate=0.1,
    random_state=42
)

# MLflow tracking
mlflow.set_experiment("stock_price_prediction")

with mlflow.start_run():
    # Log params
    mlflow.log_param("model_type", "GradientBoostingRegressor")
    mlflow.log_param("n_estimators", 50)
    mlflow.log_param("seq_len", X.shape[1])
    
    # Train (this is FAST!)
    model.fit(X_flat, y)
    
    # Calculate score
    train_score = model.score(X_flat, y)
    mlflow.log_metric("train_r2_score", train_score)
    
    # Save model
    print("Saving model to MLflow...")
    mlflow.sklearn.log_model(model, "model")
    
    # Save scaler
    joblib.dump(scaler, "scaler.pkl")
    mlflow.log_artifact("scaler.pkl")
    
    print(f"✅ Training complete! R² Score: {train_score:.4f}")

print("Model saved successfully!")
