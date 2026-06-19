# Stock Risk Analysis System

End-to-End Machine Learning project for stock risk prediction using technical indicators.

## Features

- Data Ingestion
- Feature Engineering
- Random Forest Classification
- XGBoost Classification
- MLflow Experiment Tracking
- FastAPI Deployment
- Docker Containerization

## Technical Indicators

- Returns
- SMA20
- EMA20
- Volatility
- RSI
- MACD

## Tech Stack

- Python
- Pandas
- Scikit-Learn
- XGBoost
- MLflow
- FastAPI
- Docker

## Run Project

### Feature Engineering

python src/feature_engineering.py

### Training

python src/train.py

### API

uvicorn api.app:app --reload

### Docker

docker build -t stock-risk-analysis .
docker run -p 8000:8000 stock-risk-analysis