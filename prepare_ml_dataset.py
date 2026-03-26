import pandas as pd
import numpy as np


# =========================
# 1. CONFIG
# =========================
INPUT_CSV = "kyiv_sale_extended.csv"          # твій сирий CSV
OUTPUT_CSV = "kyiv_rent_ml_ready.csv"    # готовий CSV після очистки

# Тут назви колонок у твоєму CSV.
# ЛІВОРУЧ - як у твоєму файлі
# ПРАВОРУЧ - як ми хочемо назвати всередині пайплайну
COLUMN_MAPPING = {
    "price": "price_uah",
    "area_total_m2": "total_area",
    "number_of_rooms": "rooms",
    "floor_number": "floor",
    "floors_total": "total_floors",
    "distance_to_center": "distance_to_center_km",
    "admin_district_name_uk": "district_name",
    "metro_station_name_uk": "metro_station_name",
    "metro_line": "metro_line",
    "wall_type": "wall_type",
    "is_first_floor": "is_first_floor",
    "is_last_floor": "is_last_floor",
    "pets_allowed": "pets_allowed",
    "has_balcony": "has_balcony",
    "description": "description",
}

# Мінімальний набір, без якого ML не має сенсу
REQUIRED_COLUMNS = [
    "price_uah",
    "total_area",
    "rooms",
    "floor",
    "total_floors",
    "distance_to_center_km",
    "district_name",
    "metro_line",
    "wall_type",
    "is_first_floor",
    "is_last_floor",
    "pets_allowed",
    "has_balcony",
]

NUMERIC_COLUMNS = [
    "price_uah",
    "total_area",
    "rooms",
    "floor",
    "total_floors",
    "distance_to_center_km",
]

BINARY_COLUMNS = [
    "is_first_floor",
    "is_last_floor",
    "pets_allowed",
    "has_balcony",
]

CATEGORICAL_COLUMNS = [
    "district_name",
    "metro_station_name",
    "metro_line",
    "wall_type",
    "description",
]


# =========================
# 2. HELPERS
# =========================
def normalize_binary(value):
    """
    Приведення різних варіантів до 0/1.
    """
    if pd.isna(value):
        return np.nan

    if isinstance(value, (int, float)):
        if value in [0, 1]:
            return int(value)

    value_str = str(value).strip().lower()

    true_values = {
        "1", "true", "yes", "y", "так", "є", "да", "allowed", "available"
    }
    false_values = {
        "0", "false", "no", "n", "ні", "нет", "not allowed", "none"
    }

    if value_str in true_values:
        return 1
    if value_str in false_values:
        return 0

    return np.nan


def clean_text(value):
    if pd.isna(value):
        return np.nan
    value = str(value).strip()
    if value == "":
        return np.nan
    return value


# =========================
# 3. LOAD DATA
# =========================
df = pd.read_csv(INPUT_CSV)

print(f"Loaded raw dataset: {df.shape}")

# Перейменовуємо колонки згідно мапінгу
available_mapping = {k: v for k, v in COLUMN_MAPPING.items() if k in df.columns}
df = df.rename(columns=available_mapping)

print("\nColumns after renaming:")
print(df.columns.tolist())

# Перевіряємо наявність потрібних колонок
missing_columns = [col for col in REQUIRED_COLUMNS if col not in df.columns]
if missing_columns:
    raise ValueError(
        f"У CSV не вистачає обов'язкових колонок: {missing_columns}\n"
        f"Перевір COLUMN_MAPPING або назви колонок у файлі."
    )


# =========================
# 4. KEEP ONLY NEEDED COLUMNS
# =========================
final_columns = [col for col in COLUMN_MAPPING.values() if col in df.columns]
df = df[final_columns].copy()

print(f"\nShape after keeping needed columns: {df.shape}")


# =========================
# 5. CLEAN TYPES
# =========================
# Числові
for col in NUMERIC_COLUMNS:
    if col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

# Бінарні
for col in BINARY_COLUMNS:
    if col in df.columns:
        df[col] = df[col].apply(normalize_binary)

# Категоріальні / текст
for col in CATEGORICAL_COLUMNS:
    if col in df.columns:
        df[col] = df[col].apply(clean_text)


# =========================
# 6. DROP DUPLICATES
# =========================
before_duplicates = len(df)
df = df.drop_duplicates()
after_duplicates = len(df)

print(f"\nRemoved duplicates: {before_duplicates - after_duplicates}")


# =========================
# 7. DROP ROWS WITH CRITICAL MISSING VALUES
# =========================
before_missing = len(df)
df = df.dropna(subset=REQUIRED_COLUMNS)
after_missing = len(df)

print(f"Removed rows with missing required values: {before_missing - after_missing}")


# =========================
# 8. BASIC OUTLIER FILTERING
# =========================
before_outliers = len(df)

# Фільтри можна підкоригувати під твій датасет
df = df[
    (df["price_uah"] >= 3000) &
    (df["price_uah"] <= 300000) &
    (df["total_area"] >= 10) &
    (df["total_area"] <= 500) &
    (df["rooms"] >= 1) &
    (df["rooms"] <= 10) &
    (df["floor"] >= 1) &
    (df["floor"] <= 100) &
    (df["total_floors"] >= 1) &
    (df["total_floors"] <= 100) &
    (df["floor"] <= df["total_floors"]) &
    (df["distance_to_center_km"] >= 0) &
    (df["distance_to_center_km"] <= 50)
]

after_outliers = len(df)
print(f"Removed outlier rows: {before_outliers - after_outliers}")


# =========================
# 9. FEATURE ENGINEERING
# =========================
df["price_per_m2"] = df["price_uah"] / df["total_area"]

# Додатковий фільтр для price_per_m2
before_ppm2 = len(df)
df = df[
    (df["price_per_m2"] >= 50) &
    (df["price_per_m2"] <= 10000)
]
after_ppm2 = len(df)

print(f"Removed rows by price_per_m2 filter: {before_ppm2 - after_ppm2}")


# =========================
# 10. FINAL TYPE FIX
# =========================
for col in ["rooms", "floor", "total_floors"] + BINARY_COLUMNS:
    if col in df.columns:
        df[col] = df[col].astype(int)

for col in ["district_name", "metro_station_name", "metro_line", "wall_type"]:
    if col in df.columns:
        df[col] = df[col].astype("string")

if "description" in df.columns:
    df["description"] = df["description"].astype("string")


# =========================
# 11. FINAL CHECK
# =========================
print("\nFinal dataset info:")
print(df.info())

print("\nFinal dataset shape:")
print(df.shape)

print("\nMissing values:")
print(df.isna().sum())

print("\nSample rows:")
print(df.head())


# =========================
# 12. SAVE
# =========================
df.to_csv(OUTPUT_CSV, index=False, encoding="utf-8-sig")
print(f"\nSaved cleaned dataset to: {OUTPUT_CSV}")