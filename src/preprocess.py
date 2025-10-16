import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler

def load_data(file_path="../data/google_stock.csv"):
    # Read CSV and ignore non-numeric columns
    df = pd.read_csv(file_path, index_col=0)  # first column (Date) as index
    df = df.apply(pd.to_numeric, errors='coerce')  # convert all columns to numeric, NaN if fails
    df = df.dropna()  # drop any rows with NaN (from non-numeric)
    return df

def preprocess_lstm(df, seq_len=60):
    data = df['Close'].values.reshape(-1,1)
    
    scaler = MinMaxScaler()
    scaled_data = scaler.fit_transform(data)

    X, y = [], []
    for i in range(seq_len, len(scaled_data)):
        X.append(scaled_data[i-seq_len:i, 0])
        y.append(scaled_data[i, 0])
    X, y = np.array(X), np.array(y)
    X = X.reshape(X.shape[0], X.shape[1], 1)
    return X, y, scaler

if __name__ == "__main__":
    df = load_data()
    print("Columns in CSV:", df.columns)
    X, y, scaler = preprocess_lstm(df)
    print("Data preprocessed for LSTM.")
