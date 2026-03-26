import time
import warnings
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from catboost import CatBoostRegressor

try:
    from xgboost import XGBRegressor
    XGBOOST_AVAILABLE = True
except Exception as e:
    print(f"XGBoost is unavailable: {e}")
    XGBOOST_AVAILABLE = False

warnings.filterwarnings("ignore")

DATA_PATH = "kyiv_rent_with_text_and_sentiment_features.csv"
TARGET = "price_uah"

NUMERIC_FEATURES = [
    "total_area", "rooms", "floor", "total_floors", "distance_to_center_km",
    "description_word_count", "description_char_count",
    "positive_word_count", "premium_word_count",
    "negative_word_count", "description_sentiment_score"
]

CATEGORICAL_FEATURES = [
    "district_name", "metro_line", "wall_type", "metro_station_name"
]

BINARY_FEATURES = [
    "is_first_floor", "is_last_floor", "pets_allowed", "has_balcony",
    "has_renovation", "has_furniture", "has_appliances",
    "has_air_conditioning", "has_parking", "has_generator",
    "has_shelter", "is_new_building_text", "near_metro_text",
    "pet_friendly_text", "has_balcony_text", "has_wifi_text",
    "has_security_text", "is_luxury_text"
]

FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES + BINARY_FEATURES


def mean_absolute_percentage_error_safe(y_true, y_pred):
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    mask = y_true != 0
    if mask.sum() == 0:
        return np.nan
    return np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100


def evaluate_model(name, model, X_train, X_test, y_train, y_test):
    start_time = time.time()
    model.fit(X_train, y_train)
    train_time = time.time() - start_time
    y_pred = model.predict(X_test)

    return {
        "model": name,
        "MAE": round(mean_absolute_error(y_test, y_pred), 2),
        "RMSE": round(np.sqrt(mean_squared_error(y_test, y_pred)), 2),
        "R2": round(r2_score(y_test, y_pred), 4),
        "MAPE_%": round(mean_absolute_percentage_error_safe(y_test, y_pred), 2),
        "train_time_sec": round(train_time, 2),
    }


df = pd.read_csv(DATA_PATH)
df = df[FEATURES + [TARGET]].copy()
df = df.dropna(subset=[TARGET]).drop_duplicates()

for col in NUMERIC_FEATURES + BINARY_FEATURES:
    df[col] = pd.to_numeric(df[col], errors="coerce")

for col in CATEGORICAL_FEATURES:
    df[col] = df[col].astype("string")

X = df[FEATURES]
y = pd.to_numeric(df[TARGET], errors="coerce")

X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.30, random_state=42)
X_valid, X_test, y_valid, y_test = train_test_split(X_temp, y_temp, test_size=0.50, random_state=42)

X_train_full = pd.concat([X_train, X_valid], axis=0)
y_train_full = pd.concat([y_train, y_valid], axis=0)

numeric_transformer = Pipeline(steps=[("imputer", SimpleImputer(strategy="median"))])
categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore"))
])
binary_transformer = Pipeline(steps=[("imputer", SimpleImputer(strategy="most_frequent"))])

preprocessor = ColumnTransformer(transformers=[
    ("num", numeric_transformer, NUMERIC_FEATURES),
    ("cat", categorical_transformer, CATEGORICAL_FEATURES),
    ("bin", binary_transformer, BINARY_FEATURES),
])

models = {
    "Linear Regression": Pipeline([("preprocessor", preprocessor), ("model", LinearRegression())]),
    "Decision Tree": Pipeline([("preprocessor", preprocessor), ("model", DecisionTreeRegressor(
        random_state=42, max_depth=12, min_samples_split=10, min_samples_leaf=5
    ))]),
    "Random Forest": Pipeline([("preprocessor", preprocessor), ("model", RandomForestRegressor(
        n_estimators=300, random_state=42, max_depth=20, min_samples_split=5, min_samples_leaf=2, n_jobs=-1
    ))]),
    "CatBoost": Pipeline([("preprocessor", preprocessor), ("model", CatBoostRegressor(
        iterations=500, depth=8, learning_rate=0.05, loss_function="RMSE", verbose=0, random_state=42
    ))]),
}

if XGBOOST_AVAILABLE:
    models["XGBoost"] = Pipeline([("preprocessor", preprocessor), ("model", XGBRegressor(
        n_estimators=500, max_depth=8, learning_rate=0.05, subsample=0.8,
        colsample_bytree=0.8, objective="reg:squarederror", random_state=42, n_jobs=-1
    ))])

results = []
for name, model in models.items():
    print(f"Training {name}...")
    results.append(evaluate_model(name, model, X_train_full, X_test, y_train_full, y_test))

results_df = pd.DataFrame(results).sort_values(by="RMSE", ascending=True)
print(results_df)
results_df.to_csv("model_comparison_with_text_and_sentiment.csv", index=False)
print("Saved: model_comparison_with_text_and_sentiment.csv")