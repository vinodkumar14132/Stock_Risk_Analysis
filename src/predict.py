import joblib
import pandas as pd

model = joblib.load(
    "models/random_forest.pkl"
)

sample = pd.DataFrame([{
    "Returns": 0.02,
    "SMA20": 180.5,
    "EMA20": 181.2,
    "Volatility": 0.03,
    "RSI": 55.0,
    "MACD": 1.2
}])

prediction = model.predict(sample)

print("Prediction:", prediction[0])