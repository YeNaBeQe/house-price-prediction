import pandas as pd
import re
import os

CURRENT_YEAR = 1405


def persian_to_english_digits(text):

    if pd.isna(text):
        return text

    table = str.maketrans(
        "۰۱۲۳۴۵۶۷۸۹",
        "0123456789"
    )

    return str(text).translate(table)


def extract_number(text):

    if pd.isna(text):
        return None

    text = persian_to_english_digits(text)

    text = (
        str(text)
        .replace(",", "")
        .replace("،", "")
        .replace("٬", "")
    )

    nums = re.findall(r"\d+", text)

    if nums:
        return int(nums[0])

    return None


def extract_floor(text):

    if pd.isna(text):
        return None

    text = str(text)

    if "همکف" in text:
        return 0

    return extract_number(text)


def normalize_link(series):
    return (
        series
        .astype(str)
        .str.strip()
        .str.split("?").str[0]
    )


print("در حال تمیز کردن داده‌ها...")

df = pd.read_csv("all_historical_data.csv")


for col in [
    "آسانسور",
    "پارکینگ",
    "انباری"
]:

    if col not in df.columns:
        df[col] = 0


if "محله" not in df.columns:
    df["محله"] = "نامشخص"

df["محله"] = (
    df["محله"]
    .fillna("نامشخص")
    .astype(str)
)


df["قیمت کل (عدد)"] = df["قیمت کل"].apply(extract_number)

df["متراژ (عدد)"] = df["متراژ"].apply(extract_number)

df["سال ساخت (عدد)"] = df["سال ساخت"].apply(extract_number)

df["تعداد اتاق (عدد)"] = df["تعداد اتاق"].apply(extract_number)

MAX_FLOOR_TEXT_LEN = 60
is_floor_text_bad = df["طبقه"].astype(str).str.len() > MAX_FLOOR_TEXT_LEN
n_floor_text_bad = int(is_floor_text_bad.sum())
if n_floor_text_bad:
    print(f"{n_floor_text_bad} مقدار «طبقه» با متن غیرمعقول‌بلند (بیش از {MAX_FLOOR_TEXT_LEN} کاراکتر) "
          f"پیدا شد - قبل از استخراج عدد به «نامشخص» تبدیل شد.")
    df.loc[is_floor_text_bad, "طبقه"] = "نامشخص"

df["طبقه (عدد)"] = df["طبقه"].apply(extract_floor)

# رکوردهای قدیمی آرشیو گاهی طبقه‌ی اشتباه دارن
MAX_REASONABLE_FLOOR = 20

n_bad_floor = (df["طبقه (عدد)"] > MAX_REASONABLE_FLOOR).sum()
if n_bad_floor:
    print(f"{n_bad_floor} مقدار «طبقه» غیرمعقول (بالای {MAX_REASONABLE_FLOOR}) پیدا شد - به «نامشخص» تبدیل شد.")
    df.loc[df["طبقه (عدد)"] > MAX_REASONABLE_FLOOR, "طبقه (عدد)"] = None


for col in [
    "آسانسور",
    "پارکینگ",
    "انباری"
]:

    df[col] = (
        pd.to_numeric(
            df[col],
            errors="coerce"
        )
        .fillna(0)
        .astype(int)
    )


df = df.dropna(
    subset=[
        "قیمت کل (عدد)",
        "متراژ (عدد)",
        "سال ساخت (عدد)"
    ]
)


if "لینک" in df.columns:

    df["لینک"] = normalize_link(df["لینک"])

    before_dup = len(df)

    df = df.drop_duplicates(
        subset=["لینک"],
        keep="last"
    )

    print(f"ردیف‌های تکراری (بر اساس لینک نرمالایزشده) حذف شد: {before_dup - len(df)}")

else:

    df = df.drop_duplicates()


df = df[
    (df["قیمت کل (عدد)"] > 100_000_000)
    &
    (df["قیمت کل (عدد)"] < 42_000_000_000)
]


df = df[
    (df["متراژ (عدد)"] >= 20)
    &
    (df["متراژ (عدد)"] <= 500)
]


df = df[
    (df["سال ساخت (عدد)"] >= 1350)
    &
    (df["سال ساخت (عدد)"] <= CURRENT_YEAR)
]


df["سن بنا"] = (
    CURRENT_YEAR
    - df["سال ساخت (عدد)"]
)

df = df[
    (df["سن بنا"] >= 0)
    &
    (df["سن بنا"] <= 80)
]


df["قیمت هر متر"] = (
    df["قیمت کل (عدد)"]
    /
    df["متراژ (عدد)"]
)

df = df[
    (df["قیمت هر متر"] >= 1_000_000)
    &
    (df["قیمت هر متر"] <= 300_000_000)
]


OLD_CLEANED_FILE = "cleaned_apartments_data.csv"

if os.path.exists(OLD_CLEANED_FILE):
    try:
        old_cleaned = pd.read_csv(OLD_CLEANED_FILE)
        if "محله واقعی" in old_cleaned.columns and "لینک" in old_cleaned.columns:
            old_cleaned["لینک"] = normalize_link(old_cleaned["لینک"])
            neighborhood_map = dict(zip(old_cleaned["لینک"], old_cleaned["محله واقعی"]))

            df["محله واقعی"] = df["لینک"].map(neighborhood_map).fillna("نامشخص")

            n_recovered = (df["محله واقعی"] != "نامشخص").sum()
            n_new        = len(df) - n_recovered
            print(f"ستون «محله واقعی» از نسخه‌ی قبلی بازیابی شد: "
                  f"{n_recovered}/{len(df)} آگهی. "
                  f"{n_new} آگهی جدیدن و باید با get_neighborhoods.py geocode بشن.")
    except Exception as e:
        print(f"نتونستم «محله واقعی» رو از نسخه‌ی قبلی بازیابی کنم: {e}")


df.to_csv(
    "cleaned_apartments_data.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\n====================================")

print("تمیزسازی انجام شد.")

print(f"تعداد رکوردها: {len(df)}")

print(f"آسانسور: {df['آسانسور'].sum()}")

print(f"پارکینگ: {df['پارکینگ'].sum()}")

print(f"انباری: {df['انباری'].sum()}")

print("\nتعداد محله‌ها:")

print(df["محله"].value_counts().head(20))

print("====================================")
