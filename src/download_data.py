import yfinance as yf
import os

os.makedirs("../data", exist_ok=True)
df = yf.download("GOOGL", start="2010-01-01", end="2025-01-01")
df.to_csv("../data/google_stock.csv")
print("Data downloaded and saved to data/google_stock.csv")
