import mlflow
import mlflow.sklearn
import numpy as np
from preprocess import preprocess_lstm, load_data

def get_latest_model():
    client = mlflow.tracking.MlflowClient()
    experiment = client.get_experiment_by_name("stock_price_prediction")
    
    if experiment is None:
        raise ValueError("No experiment found. Train a model first!")
    
    runs = client.search_runs(
        experiment_ids=[experiment.experiment_id],
        order_by=["start_time DESC"],
        max_results=1
    )
    
    if not runs:
        raise ValueError("No runs found. Train a model first!")
    
    run_id = runs[0].info.run_id
    model_uri = f"runs:/{run_id}/model"
    return mlflow.sklearn.load_model(model_uri), run_id

def predict_next_day(model, scaler, X):
    # Flatten for sklearn
    X_flat = X.reshape(X.shape[0], -1)
    last_seq = X_flat[-1].reshape(1, -1)
    predicted_scaled = model.predict(last_seq)
    predicted_price = scaler.inverse_transform([[predicted_scaled[0]]])[0][0]
    return predicted_price

if __name__ == "__main__":
    print("Loading model...")
    model, run_id = get_latest_model()
    print(f"Loaded model from run: {run_id}")
    
    df = load_data()
    X, y, scaler = preprocess_lstm(df)
    
    predicted_price = predict_next_day(model, scaler, X)
    print(f"\nPredicted next day price: ${predicted_price:.2f}")
    
    last_actual = df['Close'].iloc[-1]
    print(f"Last actual price: ${last_actual:.2f}")
    print(f"Predicted change: {((predicted_price - last_actual) / last_actual * 100):+.2f}%")
