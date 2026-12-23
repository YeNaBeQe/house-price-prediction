import os
import pandas as pd

LIVE_FILE = "live_ads.csv"
HISTORY_FILE = "all_historical_data.csv"


def normalize_link(series):
    
    return (
        series
        .astype(str)
        .str.strip()
        .str.split("?").str[0]
    )


if not os.path.exists(LIVE_FILE):
    print("فایل live_ads.csv پیدا نشد.")
    exit()

try:
    new_df = pd.read_csv(LIVE_FILE)
except Exception as e:
    print(f"خطا در خواندن فایل live_ads.csv\n{e}")
    exit()

print(f"آگهی‌های جدید: {len(new_df)}")


if "لینک" in new_df.columns:
    new_df["لینک"] = normalize_link(new_df["لینک"])


if os.path.exists(HISTORY_FILE):

    try:
        old_df = pd.read_csv(HISTORY_FILE)

        if "لینک" in old_df.columns:
            old_df["لینک"] = normalize_link(old_df["لینک"])

        print(f"آگهی‌های آرشیو: {len(old_df)}")

    except Exception as e:

        print("آرشیو قبلی خراب بود و دوباره ساخته می‌شود.")
        print(e)

        old_df = pd.DataFrame()

    df = pd.concat(
        [old_df, new_df],
        ignore_index=True
    )

else:

    print("آرشیو قبلی وجود ندارد.")
    df = new_df.copy()


if "لینک" in df.columns:

    before = len(df)

    df = df.drop_duplicates(
        subset=["لینک"],
        keep="last"
    )

    after = len(df)

    print(f"تکراری حذف شد: {before - after}")

else:

    before = len(df)

    df = df.drop_duplicates()

    after = len(df)

    print(f"تکراری حذف شد: {before - after}")


df.reset_index(
    drop=True,
    inplace=True
)


df.to_csv(
    HISTORY_FILE,
    index=False,
    encoding="utf-8-sig"
)

print("=" * 50)
print("بروزرسانی انجام شد.")
print(f"آگهی‌های جدید: {len(new_df)}")
print(f"تعداد کل آگهی‌ها: {len(df)}")
print("=" * 50)
