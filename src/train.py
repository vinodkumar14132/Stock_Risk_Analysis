import pandas as pd
import mlflow
import mlflow.sklearn

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
df = pd.read_csv("data/processed/features.csv")
features = [
    "Returns",
    "SMA20",
    "EMA20",
    "Volatility",
    "RSI",
    "MACD"
]

X = df[features]

y = df["Target"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)
with mlflow.start_run():

    model = RandomForestClassifier(
        n_estimators=100,
        random_state=42
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(
        y_test,
        predictions
    )

    mlflow.log_param(
        "n_estimators",
        100
    )

    mlflow.log_metric(
        "accuracy",
        accuracy
    )

    mlflow.sklearn.log_model(
        model,
        "random_forest_model"
    )

    print(
        f"Accuracy: {accuracy:.4f}"
    )


importance = model.feature_importances_

for feature, score in zip(features, importance):
    print(
        f"{feature}: {score:.4f}"
    )

from xgboost import XGBClassifier
xgb_model = XGBClassifier(
    n_estimators=100,
    max_depth=5,
    learning_rate=0.1,
    random_state=42
)

xgb_model.fit(X_train, y_train)

xgb_pred = xgb_model.predict(X_test)

xgb_accuracy = accuracy_score(
    y_test,
    xgb_pred
)

print(
    f"XGBoost Accuracy: {xgb_accuracy:.4f}"
)

import joblib

joblib.dump(
    model,
    "models/random_forest.pkl"
)

print("Model Saved")