# src/features.py
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "ko_raw.csv"
OUT = ROOT / "data" / "ko_features.csv"

def build_features():
    df = pd.read_csv(RAW, parse_dates=["Date"])
    df.sort_values("Date", inplace=True)
    df["MA_20"] = df["Close"].rolling(20).mean()
    df["MA_50"] = df["Close"].rolling(50).mean()
    df["Daily_Return"] = df["Close"].pct_change()
    df["Volatility"] = df["Daily_Return"].rolling(20).std()
    df = df.dropna().reset_index(drop=True)
    df.to_csv(OUT, index=False)
    print("Saved features to:", OUT)

if __name__ == "__main__":
    build_features()
