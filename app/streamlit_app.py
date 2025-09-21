# app/streamlit_app.py
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "ko_features.csv"
MODEL = ROOT / "models" / "rf_ko.joblib"

st.title("Coca-Cola (KO) — Live Prediction ")

df = pd.read_csv(DATA, parse_dates=["Date"])
st.line_chart(df.set_index("Date")[["Close","MA_20","MA_50"]])

st.write("Latest date:", df["Date"].iloc[-1])
if st.button("Predict latest"):
    model = joblib.load(MODEL)
    features = ["Open","High","Low","Volume","MA_20","MA_50","Daily_Return","Volatility"]
    latest = df.iloc[-1][features].values.reshape(1, -1)
    pred = model.predict(latest)[0]
    st.metric("Predicted next Close", f"${pred:.2f}")
