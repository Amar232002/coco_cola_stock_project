# src/train_model.py
import joblib
import pandas as pd
from pathlib import Path
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "ko_features.csv"
MODEL_DIR = ROOT / "models"
MODEL_DIR.mkdir(exist_ok=True)

def train():
    df = pd.read_csv(DATA, parse_dates=["Date"])
    features = ["Open","High","Low","Volume","MA_20","MA_50","Daily_Return","Volatility"]
    df = df.dropna()
    split = int(len(df) * 0.8)
    train = df.iloc[:split]
    test = df.iloc[split:]
    X_train, y_train = train[features], train["Close"]
    X_test, y_test = test[features], test["Close"]

    model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    print("MAE:", mean_absolute_error(y_test, preds))
    joblib.dump(model, MODEL_DIR / "rf_ko.joblib")
    print("Model saved to:", MODEL_DIR / "rf_ko.joblib")

if __name__ == "__main__":
    train()
