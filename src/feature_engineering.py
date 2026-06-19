import pandas as pd

df = pd.read_csv("data/raw/aapl.csv")

print(df.head())
print(df.dtypes)
df["Returns"] = df["Close"].pct_change()

df["SMA20"] = df["Close"].rolling(window=20).mean()

df["EMA20"] = df["Close"].ewm(span=20).mean()

df["Volatility"] = df["Returns"].rolling(window=20).std()

df["Target"] = (
    df["Close"].shift(-1) > df["Close"]
).astype(int)

print(df[[
    "Close",
    "Returns",
    "SMA20",
    "EMA20",
    "Volatility",
    "Target"
]].head(25))

df = df.dropna()

print(df.shape)


delta = df["Close"].diff()

gain = delta.where(delta > 0, 0)

loss = -delta.where(delta < 0, 0)

avg_gain = gain.rolling(window=14).mean()

avg_loss = loss.rolling(window=14).mean()

rs = avg_gain / avg_loss

df["RSI"] = 100 - (100 / (1 + rs))

ema12 = df["Close"].ewm(span=12).mean()

ema26 = df["Close"].ewm(span=26).mean()

df["MACD"] = ema12 - ema26
print(df.head())

print(
    df[
        [
            "Close",
            "RSI",
            "MACD"
        ]
    ].tail()
)

df.to_csv(
    "data/processed/features.csv",
    index=False
)