# src/fetch_data.py
import yfinance as yf
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
DATA_DIR.mkdir(exist_ok=True)

def fetch_save(ticker="KO", start="2015-01-01"):
    df = yf.download(ticker, start=start, progress=False)
    df.reset_index(inplace=True)
    out = DATA_DIR / "ko_raw.csv"
    df.to_csv(out, index=False)
    print("Saved raw data to:", out)

if __name__ == "__main__":
    fetch_save()
