from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import pandas as pd

app = FastAPI()

model = joblib.load(
    "models/random_forest.pkl"
)

class StockData(BaseModel):
    Returns: float
    SMA20: float
    EMA20: float
    Volatility: float
    RSI: float
    MACD: float

@app.get("/")
def home():
    return {
        "message": "Stock Risk Analysis API Running"
    }

@app.post("/predict")
def predict(stock: StockData):

    df = pd.DataFrame([{
        "Returns": stock.Returns,
        "SMA20": stock.SMA20,
        "EMA20": stock.EMA20,
        "Volatility": stock.Volatility,
        "RSI": stock.RSI,
        "MACD": stock.MACD
    }])

    prediction = model.predict(df)

    return {
        "prediction": int(prediction[0])
    }