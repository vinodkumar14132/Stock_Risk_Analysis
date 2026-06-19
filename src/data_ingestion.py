import yfinance as yf

ticker = "AAPL"

data = yf.download(
    ticker,
    start="2018-01-01",
    end="2025-01-01"
)



data.columns=data.columns.get_level_values(0)
print(data.columns)
print(data.head())
data.to_csv("data/raw/aapl.csv")