import os
import time
import pandas as pd
import requests


def load_api_key():
    key = os.environ.get("NESHAN_API_KEY")
    if key:
        return key

    key_file = "neshan_api_key.txt"
    if os.path.exists(key_file):
        with open(key_file, "r", encoding="utf-8") as f:
            key = f.read().strip()
        if key:
            return key

    print("API Key نشان پیدا نشد.")
    print("   یکی از این دو راه رو انتخاب کن:")
    print("   ۱) متغیر محیطی NESHAN_API_KEY رو تنظیم کن، یا")
    print(f"   ۲) یه فایل به اسم {key_file} کنار این اسکریپت بساز و فقط خود کلید رو توش بذار.")
    return None


NESHAN_API_KEY = load_api_key()
INPUT_FILE  = "cleaned_apartments_data.csv"
OUTPUT_FILE = "cleaned_apartments_data.csv"
CACHE_FILE  = "neighborhood_cache.csv"


CITY_CONTEXT   = "شاهرود"
REQUEST_DELAY  = 0.35
SAVE_EVERY     = 20
MAX_RETRIES    = 2

SHAHROUD_BBOX = {
    "lat_min": 36.35, "lat_max": 36.47,
    "lng_min": 54.90, "lng_max": 55.03,
}

GEOCODE_URL = "https://api.neshan.org/v4/geocoding"
REVERSE_URL = "https://api.neshan.org/v5/reverse"

HEADERS = {"Api-Key": NESHAN_API_KEY}

RETRYABLE_SOURCES = {"network_error", "no_result"}


def load_cache():
    if os.path.exists(CACHE_FILE):
        df = pd.read_csv(CACHE_FILE)
        return {row["خیابان"]: dict(row) for _, row in df.iterrows()}
    return {}


def save_cache(cache):
    if cache:
        pd.DataFrame(list(cache.values())).to_csv(
            CACHE_FILE, index=False, encoding="utf-8-sig"
        )


def in_shahroud_bbox(lat, lng):
    b = SHAHROUD_BBOX
    return (b["lat_min"] <= lat <= b["lat_max"]) and (b["lng_min"] <= lng <= b["lng_max"])


def _get_with_retry(url, params):
    last_err = None
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            resp = requests.get(url, headers=HEADERS, params=params, timeout=10)
            return resp.json(), None
        except Exception as e:
            last_err = e
            if attempt < MAX_RETRIES:
                time.sleep(1.5 * attempt)
    return None, last_err


def geocode_address(street_text):
    query = f"{CITY_CONTEXT}، {street_text}"
    data, err = _get_with_retry(GEOCODE_URL, {"address": query})

    if err is not None:
        print(f"    خطای شبکه در geocoding «{query}»: {err}")
        return None, None, "network_error"

    if data.get("status") == "OK" and data.get("location"):
        loc = data["location"]
        return loc["y"], loc["x"], "ok"

    print(f"    geocode بی‌نتیجه برای «{query}» -> {data.get('status')}")
    return None, None, "no_result"


def reverse_geocode(lat, lng):
    data, err = _get_with_retry(REVERSE_URL, {"lat": lat, "lng": lng})

    if err is not None:
        print(f"    خطای شبکه در reverse: {err}")
        return "نامشخص", "network_error"

    if data.get("status") != "OK":
        print(f"    reverse بی‌نتیجه -> {data.get('status')}")
        return "نامشخص", "no_result"

    if data.get("neighbourhood"):
        return data["neighbourhood"], "neshan_neighbourhood"
    if data.get("district"):
        return data["district"], "neshan_district_fallback"
    if data.get("place"):
        return data["place"], "neshan_place_fallback"

    return "نامشخص", "no_result"


def resolve_one(street_text, cache):
    if street_text in cache and cache[street_text].get("منبع") not in RETRYABLE_SOURCES:
        return

    clean_text = " ".join(str(street_text).split())

    lat, lng, geo_status = geocode_address(clean_text)

    if geo_status == "network_error":
        cache[street_text] = {
            "خیابان": street_text, "lat": None, "lng": None,
            "محله واقعی": "نامشخص", "منبع": "network_error",
        }
        return

    if lat is None:
        cache[street_text] = {
            "خیابان": street_text, "lat": None, "lng": None,
            "محله واقعی": "نامشخص", "منبع": "no_result",
        }
        return

    time.sleep(REQUEST_DELAY)

    if not in_shahroud_bbox(lat, lng):
        print(f"    مختصات بیرون از بازه‌ی شاهروده (احتمالاً به شهر اشتباه resolve شده) - نامشخص گذاشته شد.")
        cache[street_text] = {
            "خیابان": street_text, "lat": lat, "lng": lng,
            "محله واقعی": "نامشخص", "منبع": "out_of_bbox",
        }
        return

    result, source = reverse_geocode(lat, lng)

    cache[street_text] = {
        "خیابان": street_text, "lat": lat, "lng": lng,
        "محله واقعی": result, "منبع": source,
    }

    time.sleep(REQUEST_DELAY)


def main():
    if not NESHAN_API_KEY:
        return

    if not os.path.exists(INPUT_FILE):
        print(f"فایل {INPUT_FILE} پیدا نشد.")
        return

    df = pd.read_csv(INPUT_FILE)

    unique_streets = sorted(
        s for s in df["محله"].dropna().unique() if s != "نامشخص"
    )

    print(f"تعداد خیابان/محله‌های یکتا برای بررسی: {len(unique_streets)}")

    cache = load_cache()
    need_retry = sum(
        1 for s in unique_streets
        if s in cache and cache[s].get("منبع") in RETRYABLE_SOURCES
    )
    already_ok = sum(
        1 for s in unique_streets
        if s in cache and cache[s].get("منبع") not in RETRYABLE_SOURCES
    )
    print(f"   ({already_ok} تای اون‌ها قبلاً با نتیجه‌ی قطعی پردازش شدن، "
          f"{need_retry} تا نیاز به retry دارن)")

    for i, street in enumerate(unique_streets):
        if street in cache and cache[street].get("منبع") not in RETRYABLE_SOURCES:
            continue

        print(f"  [{i+1}/{len(unique_streets)}] {street!r}", end=" -> ")
        resolve_one(street, cache)
        print(f"{cache[street]['محله واقعی']}  (منبع: {cache[street]['منبع']})")

        if (i + 1) % SAVE_EVERY == 0:
            save_cache(cache)

    save_cache(cache)

    mapping = {k: v["محله واقعی"] for k, v in cache.items()}
    df["محله واقعی"] = df["محله"].map(mapping).fillna("نامشخص")

    df.to_csv(OUTPUT_FILE, index=False, encoding="utf-8-sig")

    print("\n" + "=" * 50)
    print(f"ذخیره شد: {OUTPUT_FILE}")
    print(f"cache ذخیره شد: {CACHE_FILE}")

    src_counts = pd.DataFrame(list(cache.values()))["منبع"].value_counts()
    print("\nتوزیع منبع نتایج:")
    print(src_counts)

    print("\nتوزیع محله‌های واقعی (۲۰ تای پرتکرار):")
    print(df["محله واقعی"].value_counts().head(20))
    unknown_pct = (df["محله واقعی"] == "نامشخص").sum() / len(df) * 100
    print(f"\nنامشخص: {unknown_pct:.1f}٪ از رکوردها")
    print("=" * 50)


if __name__ == "__main__":
    main()
