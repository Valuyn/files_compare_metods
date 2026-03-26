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


# =========================
# 1. CONFIG
# =========================
DATA_PATH = "kyiv_rent_ml_ready.csv"
TARGET = "price_uah"

NUMERIC_FEATURES = [
    "total_area",
    "rooms",
    "floor",
    "total_floors",
    "distance_to_center_km",
]

CATEGORICAL_FEATURES = [
    "district_name",
    "metro_line",
    "wall_type",
    "metro_station_name",   # <-- нова фіча
]

BINARY_FEATURES = [
    "is_first_floor",
    "is_last_floor",
    "pets_allowed",
    "has_balcony",
]

FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES + BINARY_FEATURES


# =========================
# 2. METRICS
# =========================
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

    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)
    mape = mean_absolute_percentage_error_safe(y_test, y_pred)

    return {
        "model": name,
        "MAE": round(mae, 2),
        "RMSE": round(rmse, 2),
        "R2": round(r2, 4),
        "MAPE_%": round(mape, 2),
        "train_time_sec": round(train_time, 2),
    }


# =========================
# 3. LOAD DATA
# =========================
df = pd.read_csv(DATA_PATH)

required_columns = FEATURES + [TARGET]
missing_columns = [col for col in required_columns if col not in df.columns]

if missing_columns:
    raise ValueError(
        f"У файлі не вистачає колонок: {missing_columns}\n"
        f"Перевір kyiv_rent_ml_ready.csv"
    )

df = df[required_columns].copy()

df = df.dropna(subset=[TARGET])
df[TARGET] = pd.to_numeric(df[TARGET], errors="coerce")
df = df.dropna(subset=[TARGET])

for col in NUMERIC_FEATURES + BINARY_FEATURES:
    df[col] = pd.to_numeric(df[col], errors="coerce")

for col in CATEGORICAL_FEATURES:
    df[col] = df[col].astype("string")

df = df.drop_duplicates()

print(f"Dataset shape after cleaning: {df.shape}")


# =========================
# 4. SPLIT
# =========================
X = df[FEATURES]
y = df[TARGET]

X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.30, random_state=42
)

X_valid, X_test, y_valid, y_test = train_test_split(
    X_temp, y_temp, test_size=0.50, random_state=42
)

X_train_full = pd.concat([X_train, X_valid], axis=0)
y_train_full = pd.concat([y_train, y_valid], axis=0)

print(f"Train shape: {X_train_full.shape}")
print(f"Test shape: {X_test.shape}")


# =========================
# 5. PREPROCESSING
# =========================
numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median"))
])

categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore"))
])

binary_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent"))
])

preprocessor = ColumnTransformer(transformers=[
    ("num", numeric_transformer, NUMERIC_FEATURES),
    ("cat", categorical_transformer, CATEGORICAL_FEATURES),
    ("bin", binary_transformer, BINARY_FEATURES),
])


# =========================
# 6. MODELS
# =========================
models = {
    "Linear Regression": Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("model", LinearRegression())
    ]),

    "Decision Tree": Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("model", DecisionTreeRegressor(
            random_state=42,
            max_depth=12,
            min_samples_split=10,
            min_samples_leaf=5
        ))
    ]),

    "Random Forest": Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("model", RandomForestRegressor(
            n_estimators=300,
            random_state=42,
            max_depth=20,
            min_samples_split=5,
            min_samples_leaf=2,
            n_jobs=-1
        ))
    ]),

    "CatBoost": Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("model", CatBoostRegressor(
            iterations=500,
            depth=8,
            learning_rate=0.05,
            loss_function="RMSE",
            verbose=0,
            random_state=42
        ))
    ]),
}

if XGBOOST_AVAILABLE:
    models["XGBoost"] = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("model", XGBRegressor(
            n_estimators=500,
            max_depth=8,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            objective="reg:squarederror",
            random_state=42,
            n_jobs=-1
        ))
    ])


# =========================
# 7. TRAIN & EVALUATE
# =========================
results = []

for name, model in models.items():
    print(f"Training {name}...")
    metrics = evaluate_model(
        name=name,
        model=model,
        X_train=X_train_full,
        X_test=X_test,
        y_train=y_train_full,
        y_test=y_test
    )
    results.append(metrics)

results_df = pd.DataFrame(results)
results_df = results_df.sort_values(by="RMSE", ascending=True)

print("\n=== MODEL COMPARISON WITH METRO STATION ===")
print(results_df)

results_df.to_csv("model_comparison_with_metro_station.csv", index=False)
print("\nSaved: model_comparison_with_metro_station.csv")