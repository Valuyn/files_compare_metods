import re
import pandas as pd
import numpy as np

INPUT_CSV = "kyiv_rent_ml_ready.csv"
OUTPUT_CSV = "kyiv_rent_with_text_features.csv"


def safe_text(x):
    if pd.isna(x):
        return ""
    return str(x).lower().strip()


def contains_any(text, keywords):
    return int(any(kw in text for kw in keywords))


def extract_text_features(text):
    text = safe_text(text)

    features = {
        "has_renovation": contains_any(text, [
            "ремонт", "євроремонт", "дизайнерський ремонт",
            "авторський ремонт", "новий ремонт", "сучасний ремонт"
        ]),
        "has_furniture": contains_any(text, [
            "меблі", "з меблями", "меблирована", "диван", "ліжко",
            "шафа", "кухня", "стіл", "крісло"
        ]),
        "has_appliances": contains_any(text, [
            "техніка", "пральна машина", "холодильник", "мікрохвильова",
            "посудомийна машина", "телевізор", "духова шафа", "плита"
        ]),
        "has_air_conditioning": contains_any(text, [
            "кондиціонер", "кондиционер"
        ]),
        "has_parking": contains_any(text, [
            "паркінг", "парковка", "підземний паркінг", "место для авто"
        ]),
        "has_generator": contains_any(text, [
            "генератор", "є генератор"
        ]),
        "has_shelter": contains_any(text, [
            "укриття", "убежище"
        ]),
        "is_new_building_text": contains_any(text, [
            "новобудова", "новострой", "жк", "житловий комплекс"
        ]),
        "near_metro_text": contains_any(text, [
            "біля метро", "поруч метро", "рядом с метро", "до метро",
            "в пішій доступності до метро"
        ]),
        "pet_friendly_text": contains_any(text, [
            "можна з тваринами", "з тваринами", "можно с животными",
            "домашні тварини", "pets"
        ]),
        "has_balcony_text": contains_any(text, [
            "балкон", "лоджія", "лоджия"
        ]),
        "has_wifi_text": contains_any(text, [
            "wi-fi", "wifi", "інтернет", "интернет"
        ]),
        "has_security_text": contains_any(text, [
            "охорона", "консьєрж", "консьерж", "закрита територія",
            "відеоспостереження", "видеонаблюдение"
        ]),
        "is_luxury_text": contains_any(text, [
            "еліт", "преміум", "vip", "luxury", "дизайнерський",
            "видова", "панорамні вікна"
        ]),
    }

    return features


df = pd.read_csv(INPUT_CSV)

if "description" not in df.columns:
    raise ValueError("У файлі немає колонки 'description'")

feature_rows = df["description"].apply(extract_text_features)
features_df = pd.DataFrame(feature_rows.tolist())

df_result = pd.concat([df, features_df], axis=1)

for col in features_df.columns:
    df_result[col] = df_result[col].fillna(0).astype(int)

df_result.to_csv(OUTPUT_CSV, index=False, encoding="utf-8-sig")

print("Saved:", OUTPUT_CSV)
print("New columns:")
print(features_df.columns.tolist())
print(df_result[features_df.columns].sum().sort_values(ascending=False))