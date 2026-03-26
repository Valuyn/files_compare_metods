import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

KYIV_CENTER_LAT = 50.4501
KYIV_CENTER_LON = 30.5234
metro_station_to_line = {
    "академмістечко": "red",
    "житомирська": "red",
    "святошин": "red",
    "нивки": "red",
    "берестейська": "red",
    "шулявська": "red",
    "політехнічний інститут": "red",
    "вокзальна": "red",
    "університет": "red",
    "театральна": "red",
    "хрещатик": "red",
    "арсенальна": "red",
    "дніпро": "red",
    "гідропарк": "red",
    "лівобережна": "red",
    "дарниця": "red",
    "чернігівська": "red",
    "лісова": "red",

    "героїв дніпра": "blue",
    "мінська": "blue",
    "оболонь": "blue",
    "почайна": "blue",
    "тараса шевченка": "blue",
    "контрактова площа": "blue",
    "поштова площа": "blue",
    "майдан незалежності": "blue",
    "площа українських героїв": "blue",
    "олімпійська": "blue",
    "палац україна": "blue",
    "либідська": "blue",
    "деміївська": "blue",
    "голосіївська": "blue",
    "васильківська": "blue",
    "виставковий центр": "blue",
    "іподром": "blue",
    "теремки": "blue",

    "сирець": "green",
    "Звіринецька(Дружби народів)": "green",
    "дорогожичі": "green",
    "лук’янівська": "green",
    "лук'янівська": "green",
    "золоті ворота": "green",
    "палац спорту": "green",
    "кловська": "green",
    "печерська": "green",
    "звіринецька": "green",
    "видубичі": "green",
    "славутич": "green",
    "осокорки": "green",
    "позняки": "green",
    "харківська": "green",
    "вирлиця": "green",
    "бориспільська": "green",
    "червоний хутір": "green",
}


def to_float(x):
    if x is None:
        return np.nan
    if isinstance(x, (int, float)):
        return float(x)
    if isinstance(x, str):
        s = x.strip().replace(" ", "").replace(",", ".")
        if s == "":
            return np.nan
        try:
            return float(s)
        except ValueError:
            return np.nan
    return np.nan


def to_int(x):
    if x is None:
        return np.nan
    if isinstance(x, int):
        return x
    if isinstance(x, float):
        if np.isnan(x):
            return np.nan
        return int(x)
    if isinstance(x, str):
        s = x.strip().replace(" ", "").replace(",", ".")
        if s == "":
            return np.nan
        try:
            return int(float(s))
        except ValueError:
            return np.nan
    return np.nan


def text_or_empty(value):
    return value.strip() if isinstance(value, str) else ""


def dump_json(value):
    if value is None:
        return ""
    try:
        return json.dumps(value, ensure_ascii=False)
    except Exception:
        return ""


def haversine(lat1, lon1, lat2, lon2):
    vals = [lat1, lon1, lat2, lon2]
    for v in vals:
        if v is None or (isinstance(v, float) and math.isnan(v)):
            return np.nan

    r = 6371.0
    p = math.pi / 180.0
    dlat = (lat2 - lat1) * p
    dlon = (lon2 - lon1) * p

    a = (
        math.sin(dlat / 2) ** 2
        + math.cos(lat1 * p) * math.cos(lat2 * p) * math.sin(dlon / 2) ** 2
    )
    return 2 * r * math.asin(math.sqrt(a))


def get_first(card, *keys):
    for key in keys:
        if key in card and card[key] not in (None, "", [], {}):
            return card[key]
    return None




def main():
    input_file = Path("kyiv_rent_raw_new.jsonl")
    output_parquet = "kyiv_sale_extended.parquet"
    output_csv = "kyiv_sale_extended.csv"

    if not input_file.exists():
        raise FileNotFoundError(f"Не знайдено файл: {input_file.resolve()}")

    rows = []

    total_lines = 0
    parsed_lines = 0
    with_card = 0
    kept_lines = 0
    skipped_not_sale = 0

    print(f"Читаю файл: {input_file.resolve()}")

    with input_file.open("r", encoding="utf-8") as f:
        for i, line in enumerate(f, start=1):
            total_lines += 1

            if i % 200 == 0:
                print(f"Processed {i} rows... kept={kept_lines}")

            line = line.strip()
            if not line:
                continue

            try:
                data = json.loads(line)
                parsed_lines += 1
            except json.JSONDecodeError:
                continue

            if data.get("ok") is False:
                continue

            card = data.get("card", {})
            if not isinstance(card, dict):
                continue

            with_card += 1

            ad_id = data.get("id") or card.get("id")

            price = to_float(get_first(card, "price", "price_usd", "price_uah"))
            currency = get_first(card, "currency_type", "currency")
            if currency in ["$", "USD", "usd"]:
                price = price * 44

            rooms = to_int(get_first(card, "rooms_count", "rooms", "roomsCount"))

            area_total = to_float(get_first(card, "total_square_meters", "total_area", "totalArea"))
            area_living = to_float(get_first(card, "living_square_meters", "living_area", "livingArea"))
            area_kitchen = to_float(get_first(card, "kitchen_square_meters", "kitchen_area", "kitchenArea"))

            floor = to_int(get_first(card, "floor"))
            floors_total = to_int(get_first(card, "floors_count", "floorsCount", "total_floors"))

            lat = to_float(get_first(card, "latitude", "lat"))
            lon = to_float(get_first(card, "longitude", "lng", "lon"))

            district_id = get_first(card, "district_id", "admin_district_id", "districtId")
            district_name = get_first(card, "admin_district_name_uk", "admin_district_name_ru", "district_name")
            metro_station_name = get_first(card, "metro_station_name_uk", "metro_station_name")
            city_name = get_first(card, "city_name", "cityName")
            street_name = get_first(card, "street_name", "street", "streetName")

            title = text_or_empty(get_first(card, "beautiful_name", "title", "name"))
            description = text_or_empty(get_first(card, "description_uk", "description", "description_ru"))

            wall_type = get_first(card, "wall_type", "wallType")

            created_at = get_first(card, "created_at", "createdAt", "date_created")
            updated_at = get_first(card, "updated_at", "updatedAt", "date_update")

            photos = get_first(card, "photos", "photosOrder", "all_photos")
            characteristics = get_first(card, "characteristics_values", "characteristics", "chars")

            price_per_m2 = (
                price / area_total
                if not np.isnan(price) and not np.isnan(area_total) and area_total > 0
                else np.nan
            )

            distance_to_center_km = haversine(
                lat, lon, KYIV_CENTER_LAT, KYIV_CENTER_LON
            )

            if i <= 5:
                print(
                    f"DEBUG {i}: ad_id={ad_id}, price={price}, area={area_total}, "
                    f"ppm2={price_per_m2}, title={title[:60]}"
                )

            is_first_floor = 1 if floor == 1 else 0
            is_last_floor = 1 if floor == floors_total else 0

            text_for_flags = f"{title} {description}".lower()

            has_balcony = 1 if "балкон" in text_for_flags else 0

            pets_allowed = 1 if (
                    "тварин" in text_for_flags
                    or "животн" in text_for_flags
                    or "з тваринами" in text_for_flags
                    or "можна з котом" in text_for_flags
                    or "можно с животными" in text_for_flags
            ) else 0

            metro_line = ""
            if isinstance(metro_station_name, str) and metro_station_name.strip():
                metro_line = metro_station_to_line.get(metro_station_name.strip().lower(), "")

            rows.append({
                "ad_id": ad_id,

                "price": price,
                "currency": currency,
                "price_per_m2": price_per_m2,

                "rooms": rooms,
                "area_total_m2": area_total,
                "living_square_meters": area_living,
                "kitchen_square_meters": area_kitchen,

                "floor": floor,
                "floors_total": floors_total,

                "lat": lat,
                "lon": lon,
                "district_id": district_id,
                "district_name": district_name,
                "city_name": city_name,
                "street_name": street_name,

                "metro_station_name": metro_station_name,
                "metro_line": metro_line,

                "description": description,

                "wall_type": wall_type,

                "created_at": created_at,

                "distance_to_center_km": distance_to_center_km,

                "is_first_floor": is_first_floor,
                "is_last_floor": is_last_floor,
                "pets_allowed": pets_allowed,
                "has_balcony": has_balcony,

            })

            kept_lines += 1

    print("\n=== SUMMARY ===")
    print("Total lines:", total_lines)
    print("Parsed JSON lines:", parsed_lines)
    print("Rows with card:", with_card)
    print("Skipped as not sale:", skipped_not_sale)
    print("Kept rows:", kept_lines)

    df = pd.DataFrame(rows)

    print("Final shape:", df.shape)
    print("Columns:", df.columns.tolist())

    if df.empty:
        print("Порожній DataFrame. Перевір DEBUG і summary вище.")
        return

    df.to_parquet(output_parquet, index=False)
    df.to_csv(output_csv, index=False, encoding="utf-8")

    print("Saved:", output_parquet)
    print("Saved:", output_csv)


if __name__ == "__main__":
    main()