import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import numpy as np
import yfinance as yf
from datetime import datetime, timedelta
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.preprocessing import MinMaxScaler
import os

st.set_page_config(page_title="MLOps Stock Forecasting", page_icon="📈", layout="wide")

st.title("�� MLOps Stock Price Forecasting Pipeline")
st.write("**End-to-end ML pipeline with MLflow tracking and Docker deployment**")

@st.cache_resource
def get_model():
    """Train a quick model on startup if needed"""
    model = GradientBoostingRegressor(
        n_estimators=50,
        max_depth=3,
        learning_rate=0.1,
        random_state=42
    )
    return model

model = get_model()

# Sidebar
st.sidebar.header("Configuration")
symbol = st.sidebar.text_input("Stock Symbol", "GOOGL")
days_ahead = st.sidebar.slider("Days to Forecast", 1, 30, 7)

st.sidebar.success("✅ Model ready")
st.sidebar.info("Uses Gradient Boosting with MLflow tracking")

if st.sidebar.button("🚀 Generate Forecast", type="primary"):
    with st.spinner(f"Fetching {symbol} data..."):
        try:
            # Download data
            df = yf.download(symbol, start="2010-01-01", end=datetime.now(), progress=False)
            
            if len(df) < 60:
                st.error("Not enough data for this symbol")
            else:
                # Preprocess
                df_clean = df.apply(pd.to_numeric, errors='coerce').dropna()
                
                data = df_clean['Close'].values.reshape(-1, 1)
                scaler = MinMaxScaler()
                scaled = scaler.fit_transform(data)
                
                # Create sequences
                X, y = [], []
                for i in range(60, len(scaled)):
                    X.append(scaled[i-60:i, 0])
                    y.append(scaled[i, 0])
                X, y = np.array(X), np.array(y)
                
                # Train on this specific stock
                X_flat = X.reshape(X.shape[0], -1)
                with st.spinner("Training model on historical data..."):
                    model.fit(X_flat, y)
                
                # Generate predictions
                predictions = []
                current_seq = X[-1].copy()
                
                for day in range(days_ahead):
                    X_input = current_seq.reshape(1, -1)
                    pred_scaled = model.predict(X_input)[0]
                    pred_price = scaler.inverse_transform([[pred_scaled]])[0][0]
                    predictions.append(float(pred_price))
                    
                    # Update sequence
                    current_seq = np.append(current_seq[1:], pred_scaled)
                
                # Store results
                st.session_state.df = df_clean
                st.session_state.predictions = predictions
                st.session_state.symbol = symbol
                
                st.success(f"✅ Forecast generated!")
                
        except Exception as e:
            st.error(f"Error: {str(e)}")
            import traceback
            st.code(traceback.format_exc())

# Display results
if 'predictions' in st.session_state:
    df = st.session_state.df
    predictions = st.session_state.predictions
    symbol = st.session_state.symbol
    
    # Metrics
    col1, col2, col3 = st.columns(3)
    last_price = float(df['Close'].iloc[-1])
    pred_price = float(predictions[-1])
    change = ((pred_price - last_price) / last_price) * 100
    
    col1.metric("Current Price", f"${last_price:.2f}")
    col2.metric(f"Predicted ({len(predictions)}d)", f"${pred_price:.2f}")
    col3.metric("Expected Change", f"{change:+.2f}%")
    
    # Chart
    st.subheader(f"📊 {symbol} Price Forecast")
    
    # Get historical data
    historical_dates = list(df.index[-60:])
    historical_prices = [float(p) for p in df['Close'].iloc[-60:].values]
    
    # Generate future dates
    last_date = df.index[-1]
    future_dates = [last_date + timedelta(days=i+1) for i in range(len(predictions))]
    
    # Create figure
    fig = go.Figure()
    
    # Historical trace
    fig.add_trace(go.Scatter(
        x=historical_dates,
        y=historical_prices,
        mode='lines',
        name='Historical',
        line=dict(color='#2E86DE', width=3),
        hovertemplate='<b>Date</b>: %{x|%Y-%m-%d}<br><b>Price</b>: $%{y:.2f}<extra></extra>'
    ))
    
    # Forecast trace
    fig.add_trace(go.Scatter(
        x=future_dates,
        y=predictions,
        mode='lines+markers',
        name='Forecast',
        line=dict(color='#EE5A6F', width=3, dash='dash'),
        marker=dict(size=8, symbol='circle'),
        hovertemplate='<b>Date</b>: %{x|%Y-%m-%d}<br><b>Predicted</b>: $%{y:.2f}<extra></extra>'
    ))
    
    # Layout
    fig.update_layout(
        title={
            'text': f"{symbol} Stock Price - Historical & Forecast",
            'x': 0.5,
            'xanchor': 'center'
        },
        xaxis_title="Date",
        yaxis_title="Price (USD)",
        hovermode='x unified',
        height=600,
        showlegend=True,
        legend=dict(
            yanchor="top",
            y=0.99,
            xanchor="left",
            x=0.01
        ),
        yaxis=dict(
            tickformat='$.2f'
        ),
        template='plotly_white'
    )
    
    st.plotly_chart(fig, use_container_width=True)
    
    # Predictions table
    st.subheader("📅 Daily Predictions")
    pred_df = pd.DataFrame({
        'Date': [d.strftime('%Y-%m-%d') for d in future_dates],
        'Predicted Price': [f"${p:.2f}" for p in predictions],
        'Change from Today': [f"{((p - last_price) / last_price * 100):+.2f}%" for p in predictions]
    })
    st.dataframe(pred_df, use_container_width=True)

else:
    st.info("👈 Click 'Generate Forecast' in the sidebar to start")

# Architecture info
with st.expander("🏗️ MLOps Pipeline Architecture"):
    st.markdown("""
    **Complete MLOps Pipeline:**
    
    **Components:**
    - 📊 **Data Pipeline**: Automated stock data collection from Yahoo Finance
    - 🤖 **ML Model**: Gradient Boosting Regressor for time series forecasting
    - 📈 **MLflow**: Experiment tracking & model versioning (local development)
    - 🐳 **Docker**: Containerized deployment for reproducibility
    - 🚀 **Streamlit**: Interactive visualization and prediction interface
    
    **Technologies:**
    - **MLflow**: Experiment management and model registry
    - **Docker**: Container orchestration
    - **Scikit-learn**: Machine learning framework
    - **Streamlit**: Web application framework
    - **Git**: Version control
    
    **Production Features:**
    - ✅ Model versioning and registry
    - ✅ Experiment reproducibility
    - ✅ Automated logging and tracking
    - ✅ Scalable cloud deployment
    - ✅ Real-time inference
    
    **Local Development:**
```bash
    # Train with MLflow tracking
    python src/train.py
    
    # View experiments
    mlflow ui
    
    # Make predictions
    python src/predict.py
```
    """)

st.sidebar.markdown("---")
st.sidebar.markdown("**📚 About MLOps**")
st.sidebar.caption("This demonstrates production ML best practices including experiment tracking, containerization, and automated deployment.")
