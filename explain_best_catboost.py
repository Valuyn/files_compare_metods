import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from catboost import CatBoostRegressor, Pool
import shap
from lime.lime_tabular import LimeTabularExplainer

warnings.filterwarnings("ignore")


# =========================
# 1. CONFIG
# =========================
DATA_PATH = "kyiv_rent_ml_ready.csv"
TARGET = "price_uah"
OUTPUT_DIR = "explainability_outputs"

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
    "metro_station_name",
]

BINARY_FEATURES = [
    "is_first_floor",
    "is_last_floor",
    "pets_allowed",
    "has_balcony",
]

FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES + BINARY_FEATURES

os.makedirs(OUTPUT_DIR, exist_ok=True)


# =========================
# 2. HELPERS
# =========================
def mean_absolute_percentage_error_safe(y_true, y_pred):
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    mask = y_true != 0
    if mask.sum() == 0:
        return np.nan

    return np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100


def print_metrics(y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    mape = mean_absolute_percentage_error_safe(y_true, y_pred)

    print("\n=== CATBOOST METRICS ===")
    print(f"MAE: {mae:.2f}")
    print(f"RMSE: {rmse:.2f}")
    print(f"R2: {r2:.4f}")
    print(f"MAPE_%: {mape:.2f}")


def prepare_dataframe(df):
    df = df[FEATURES + [TARGET]].copy()

    df = df.dropna(subset=[TARGET]).drop_duplicates()
    df[TARGET] = pd.to_numeric(df[TARGET], errors="coerce")
    df = df.dropna(subset=[TARGET])

    for col in NUMERIC_FEATURES + BINARY_FEATURES:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    for col in CATEGORICAL_FEATURES:
        df[col] = df[col].astype("string")

    return df


def fill_missing(train_df, test_df):
    train_df = train_df.copy()
    test_df = test_df.copy()

    # numeric
    num_imputer = SimpleImputer(strategy="median")
    train_df[NUMERIC_FEATURES + BINARY_FEATURES] = num_imputer.fit_transform(
        train_df[NUMERIC_FEATURES + BINARY_FEATURES]
    )
    test_df[NUMERIC_FEATURES + BINARY_FEATURES] = num_imputer.transform(
        test_df[NUMERIC_FEATURES + BINARY_FEATURES]
    )

    # categorical
    cat_imputer = SimpleImputer(strategy="most_frequent")
    train_df[CATEGORICAL_FEATURES] = cat_imputer.fit_transform(train_df[CATEGORICAL_FEATURES])
    test_df[CATEGORICAL_FEATURES] = cat_imputer.transform(test_df[CATEGORICAL_FEATURES])

    # final types
    for col in BINARY_FEATURES:
        train_df[col] = train_df[col].astype(int)
        test_df[col] = test_df[col].astype(int)

    for col in CATEGORICAL_FEATURES:
        train_df[col] = train_df[col].astype(str)
        test_df[col] = test_df[col].astype(str)

    return train_df, test_df


# =========================
# 3. LOAD DATA
# =========================
df = pd.read_csv(DATA_PATH)
df = prepare_dataframe(df)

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

X_train_full, X_test = fill_missing(X_train_full, X_test)

cat_feature_indices = [X_train_full.columns.get_loc(col) for col in CATEGORICAL_FEATURES]

print("Train shape:", X_train_full.shape)
print("Test shape:", X_test.shape)


# =========================
# 4. TRAIN BEST CATBOOST
# =========================
model = CatBoostRegressor(
    iterations=500,
    depth=8,
    learning_rate=0.05,
    loss_function="RMSE",
    verbose=0,
    random_state=42
)

train_pool = Pool(
    X_train_full,
    y_train_full,
    cat_features=cat_feature_indices
)

test_pool = Pool(
    X_test,
    y_test,
    cat_features=cat_feature_indices
)

model.fit(train_pool)

y_pred = model.predict(test_pool)
print_metrics(y_test, y_pred)


# =========================
# 5. FEATURE IMPORTANCE
# =========================
feature_importance = model.get_feature_importance(train_pool)
fi_df = pd.DataFrame({
    "feature": FEATURES,
    "importance": feature_importance
}).sort_values(by="importance", ascending=False)

print("\n=== FEATURE IMPORTANCE ===")
print(fi_df)

fi_df.to_csv(os.path.join(OUTPUT_DIR, "feature_importance.csv"), index=False)

plt.figure(figsize=(10, 6))
plt.barh(fi_df["feature"][::-1], fi_df["importance"][::-1])
plt.xlabel("Importance")
plt.ylabel("Feature")
plt.title("CatBoost Feature Importance")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "feature_importance.png"), dpi=300)
plt.close()


# =========================
# 6. SHAP SUMMARY
# =========================
explainer = shap.TreeExplainer(model)

# для швидкості можна взяти частину test
X_shap = X_test.copy()
if len(X_shap) > 500:
    X_shap = X_shap.sample(500, random_state=42)

shap_values = explainer.shap_values(X_shap)

plt.figure()
shap.summary_plot(shap_values, X_shap, show=False)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "shap_summary.png"), dpi=300, bbox_inches="tight")
plt.close()

plt.figure()
shap.summary_plot(shap_values, X_shap, plot_type="bar", show=False)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "shap_summary_bar.png"), dpi=300, bbox_inches="tight")
plt.close()


# =========================
# 7. SHAP FOR ONE EXAMPLE
# =========================
example_index = 0
example_row = X_test.iloc[[example_index]]
example_shap_values = explainer.shap_values(example_row)

print("\n=== ONE EXAMPLE PREDICTION ===")
print("Features:")
print(example_row.T)
print(f"\nActual price: {y_test.iloc[example_index]:.2f}")
print(f"Predicted price: {model.predict(example_row)[0]:.2f}")

force_plot = shap.force_plot(
    explainer.expected_value,
    example_shap_values[0],
    example_row.iloc[0],
    matplotlib=True,
    show=False
)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "shap_force_plot_example.png"), dpi=300, bbox_inches="tight")
plt.close()


# =========================
# 8. LIME
# =========================
# LIME краще працює по числовій матриці, тому кодуємо категорії в codes
X_train_lime = X_train_full.copy()
X_test_lime = X_test.copy()

categorical_names_for_lime = {}
categorical_feature_indices_for_lime = []

for col in CATEGORICAL_FEATURES:
    all_values = pd.concat([X_train_lime[col], X_test_lime[col]], axis=0).astype("category")
    categories = list(all_values.cat.categories)

    X_train_lime[col] = pd.Categorical(X_train_lime[col], categories=categories).codes
    X_test_lime[col] = pd.Categorical(X_test_lime[col], categories=categories).codes

    idx = X_train_lime.columns.get_loc(col)
    categorical_feature_indices_for_lime.append(idx)
    categorical_names_for_lime[idx] = categories

# predict function for lime
def predict_fn_lime(data_np):
    data_df = pd.DataFrame(data_np, columns=FEATURES)

    for col in NUMERIC_FEATURES + BINARY_FEATURES:
        data_df[col] = pd.to_numeric(data_df[col], errors="coerce")

    for col in CATEGORICAL_FEATURES:
        idx = data_df.columns.get_loc(col)
        cats = categorical_names_for_lime[idx]

        data_df[col] = pd.to_numeric(data_df[col], errors="coerce").fillna(0).astype(int)
        data_df[col] = data_df[col].clip(lower=0, upper=len(cats) - 1)
        data_df[col] = data_df[col].apply(lambda x: cats[x])

    preds = model.predict(data_df)
    return preds.reshape(-1, 1)

explainer_lime = LimeTabularExplainer(
    training_data=X_train_lime.values,
    feature_names=FEATURES,
    mode="regression",
    categorical_features=categorical_feature_indices_for_lime,
    categorical_names=categorical_names_for_lime,
    discretize_continuous=True,
    random_state=42
)

lime_example_index = 0
lime_exp = explainer_lime.explain_instance(
    X_test_lime.iloc[lime_example_index].values,
    predict_fn_lime,
    num_features=10
)

lime_path = os.path.join(OUTPUT_DIR, "lime_example.html")
lime_exp.save_to_file(lime_path)

print(f"\nSaved LIME explanation to: {lime_path}")


# =========================
# 9. SAVE PREDICTIONS
# =========================
predictions_df = X_test.copy()
predictions_df["actual_price_uah"] = y_test.values
predictions_df["predicted_price_uah"] = y_pred
predictions_df["absolute_error"] = np.abs(predictions_df["actual_price_uah"] - predictions_df["predicted_price_uah"])
predictions_df.to_csv(os.path.join(OUTPUT_DIR, "test_predictions.csv"), index=False)

print("\nSaved files:")
print("- feature_importance.csv")
print("- feature_importance.png")
print("- shap_summary.png")
print("- shap_summary_bar.png")
print("- shap_force_plot_example.png")
print("- lime_example.html")
print("- test_predictions.csv")