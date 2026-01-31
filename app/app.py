
# -----------------------------------------------------------
# 📈 STOCK PRICE PREDICTION APP USING STREAMLIT + LSTM
# -----------------------------------------------------------

import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt
import streamlit as st

from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout


# -----------------------------------------------------------
# 🎨 STREAMLIT UI
# -----------------------------------------------------------

st.title("📈 Stock Price Prediction App (LSTM Model)")

ticker = st.text_input("Enter Stock Ticker", value="AAPL")

start_date = st.date_input("Start Date", value=pd.to_datetime("2012-01-01"))
end_date = st.date_input("End Date", value=pd.to_datetime("2025-01-01"))

if st.button("Train & Predict"):
    st.write("⏳ Downloading stock data...")

    # -----------------------------------------------------------
    # 1️⃣ LOAD DATA
    # -----------------------------------------------------------
    df = yf.download(ticker, start=str(start_date), end=str(end_date))

    if df.empty:
        st.error("Invalid ticker or no data available!")
        st.stop()

    st.success("Data loaded successfully!")
    st.line_chart(df['Close'])

    close_data = df[['Close']].values

    # -----------------------------------------------------------
    # 2️⃣ SCALE DATA
    # -----------------------------------------------------------
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled_data = scaler.fit_transform(close_data)

    # -----------------------------------------------------------
    # 3️⃣ TRAIN / TEST SPLIT
    # -----------------------------------------------------------
    train_size = int(len(scaled_data) * 0.80)
    train_data = scaled_data[:train_size]
    test_data = scaled_data[train_size - 60:]

    # -----------------------------------------------------------
    # 4️⃣ CREATE SEQUENCES
    # -----------------------------------------------------------
    def create_sequences(dataset, seq_len=60):
        X, y = [], []
        for i in range(seq_len, len(dataset)):
            X.append(dataset[i - seq_len:i, 0])
            y.append(dataset[i, 0])
        return np.array(X), np.array(y)

    X_train, y_train = create_sequences(train_data)
    X_test, y_test = create_sequences(test_data)

    # reshape for LSTM
    X_train = X_train.reshape((X_train.shape[0], X_train.shape[1], 1))
    X_test  = X_test.reshape((X_test.shape[0], X_test.shape[1], 1))

    # -----------------------------------------------------------
    # 5️⃣ BUILD MODEL
    # -----------------------------------------------------------
    st.write("📚 Building Model...")

    model = Sequential()
    model.add(LSTM(50, return_sequences=True, input_shape=(X_train.shape[1], 1)))
    model.add(Dropout(0.2))
    model.add(LSTM(50))
    model.add(Dropout(0.2))
    model.add(Dense(1))

    model.compile(optimizer='adam', loss='mean_squared_error')

    # -----------------------------------------------------------
    # 6️⃣ TRAIN MODEL
    # -----------------------------------------------------------
    st.write("🚀 Training Model (30 epochs)... This may take a bit.")
    model.fit(X_train, y_train, epochs=30, batch_size=32, verbose=0)

    # -----------------------------------------------------------
    # 7️⃣ PREDICT
    # -----------------------------------------------------------
    predicted_scaled = model.predict(X_test)
    predicted = scaler.inverse_transform(predicted_scaled)
    actual = scaler.inverse_transform(y_test.reshape(-1, 1))

    # -----------------------------------------------------------
    # 8️⃣ PLOT RESULTS
    # -----------------------------------------------------------
    st.write("📊 *Actual vs Predicted Stock Prices*")

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(actual, label="Actual Price", color="blue")
    ax.plot(predicted, label="Predicted Price", color="red")
    ax.set_title(f"{ticker} Stock Price Prediction")
    ax.set_xlabel("Days")
    ax.set_ylabel("Price")
    ax.legend()

    st.pyplot(fig)

    st.success("✅ Prediction Completed!")