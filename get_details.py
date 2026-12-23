import time
import os
import re
import pandas as pd

from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC

try:
    from colorama import init as _colorama_init, Fore, Style
    _colorama_init(autoreset=True)
except ImportError:
    class _NoColor:
        def __getattr__(self, name):
            return ""
    Fore = Style = _NoColor()


LINKS_FILE      = "apartment_links.csv"
LIVE_ADS_FILE   = "live_ads.csv"
HISTORICAL_FILE = "all_historical_data.csv"

FULL_REFRESH = False

start_time = time.time()

NEIGHBORHOOD_KEYWORDS = [
    "خ ", "بلوار ", "خیابان ", "کوچه ",
    "میدان ", "ک ", "پاساژ ", "نبش ",
    "بن‌بست ", "بن بست ",
]

MAX_NEIGHBORHOOD_LEN = 40


print(f"\n{Fore.CYAN}{'=' * 50}")
print("استخراج جزئیات آگهی‌ها - دیوار شاهرود")
print(f"{'=' * 50}{Style.RESET_ALL}")
print(f"  حالت           : {'FULL_REFRESH (همه‌ی لینک‌ها)' if FULL_REFRESH else 'فقط لینک‌های جدید'}")
print(f"{Fore.CYAN}{'=' * 50}{Style.RESET_ALL}\n")

try:
    _df   = pd.read_csv(LINKS_FILE)
    links = _df["لینک"].dropna().astype(str).tolist()
except FileNotFoundError:
    print("فایل لینک‌ها پیدا نشد.")
    exit()
except Exception as e:
    print(f"خطا در خواندن فایل لینک‌ها: {e}")
    exit()


if FULL_REFRESH:
    print("حالت FULL_REFRESH فعاله - همه‌ی لینک‌ها دوباره چک می‌شن (ممکنه طول بکشه).")
    print(f"تعداد کل لینک‌ها برای بررسی: {len(links)}")
else:
    processed_links = set()

    if os.path.exists(HISTORICAL_FILE):
        try:
            old_df = pd.read_csv(HISTORICAL_FILE)
            if "لینک" in old_df.columns:
                processed_links = set(old_df["لینک"].dropna().astype(str))
        except Exception:
            pass

    print(f"تعداد آگهی‌های موجود در آرشیو: {len(processed_links)}")

    new_links = [l for l in links if l not in processed_links]
    print(f"تعداد لینک‌های جدید برای بررسی: {len(new_links)}")

    live_links = set()
    if os.path.exists(LIVE_ADS_FILE):
        try:
            _live_df = pd.read_csv(LIVE_ADS_FILE)
            if "لینک" in _live_df.columns:
                live_links = set(_live_df["لینک"].dropna().astype(str))
        except Exception:
            pass

    print(f"تعداد آگهی‌های فعلی در live_ads.csv برای بازبینی: {len(live_links)}")

    links = list(dict.fromkeys(new_links + [l for l in live_links if l in set(links)]))
    print(f"تعداد کل لینک‌ها برای بررسی این اجرا (جدید + بازبینی زنده‌ها): {len(links)}")

if not links:
    print("هیچ آگهی جدیدی پیدا نشد.")
    exit()


def create_driver():
    for browser, DriverClass, OptionsClass in [
        ("Edge",   webdriver.Edge,   webdriver.EdgeOptions),
        ("Chrome", webdriver.Chrome, webdriver.ChromeOptions),
    ]:
        try:
            opts = OptionsClass()
            opts.add_argument("--disable-notifications")
            opts.add_argument("--start-maximized")
            driver = DriverClass(options=opts)
            print(f"مرورگر {browser} راه‌اندازی شد.")
            return driver
        except Exception:
            continue
    raise RuntimeError("هیچ مرورگری پیدا نشد.")


def clean_neighborhood(text):
    if not text or text == "نامشخص":
        return "نامشخص"

    text = text.strip()

    if len(text) > MAX_NEIGHBORHOOD_LEN:
        for sep in [" بعد از", " قبل از", " نرسیده", " نزدیک",
                    " جنب", " روبروی", " پلاک", "،", "،"]:
            if sep in text:
                text = text.split(sep)[0].strip()
                break

        if len(text) > MAX_NEIGHBORHOOD_LEN:
            return "نامشخص"

    noise_words = [
        "خوش‌قیمت", "خوش قیمت", "تمیز", "فروش", "اجاره",
        "رهن", "معاوضه", "فوری", "سند", "آماده"
    ]
    for word in noise_words:
        if word in text:
            text = text.split(word)[0].strip()

    if text.startswith("میدان "):
        parts = text.split()
        if len(parts) >= 2:
            text = " ".join(parts[:2])

    return text.strip() if text.strip() else "نامشخص"


def get_title(driver):
    try:
        return driver.find_element(By.TAG_NAME, "h1").text.strip()
    except Exception:
        return "نامشخص"


def get_top_features(driver):
    area = year = rooms = "نامشخص"
    try:
        values = driver.find_elements(
            By.CLASS_NAME, "kt-group-row-item__value"
        )
        if len(values) >= 1: area  = values[0].text.strip()
        if len(values) >= 2: year  = values[1].text.strip()
        if len(values) >= 3: rooms = values[2].text.strip()
    except Exception:
        pass
    return area, year, rooms


def get_text_feature(driver, label):
    MAX_FEATURE_VALUE_LEN = 60

    try:
        el = driver.find_element(
            By.XPATH, f"//*[contains(text(), '{label}')][not(self::h1)]"
        )
        parent = el.find_element(By.XPATH, "..")
        text   = parent.text
        if text.strip() in (label, ""):
            parent = el.find_element(By.XPATH, "../..")
            text   = parent.text
        value = text.replace(label, "").strip()
        value = " ".join(value.split()) if value else "نامشخص"

        if len(value) > MAX_FEATURE_VALUE_LEN:
            return "نامشخص"

        return value
    except Exception:
        return "نامشخص"


def get_address_and_neighborhood(page_text):
    address      = "نامشخص"
    neighborhood = "نامشخص"

    lines = page_text.split("\n")

    for line in lines:
        line = line.strip()
        if "شاهرود" not in line or len(line) < 5:
            continue

        address = line

        if "،" in line:
            parts = [p.strip() for p in line.split("،")]
            for part in parts:
                if part and "شاهرود" not in part and len(part) >= 3:
                    neighborhood = clean_neighborhood(part)
                    break
        break

    if neighborhood == "نامشخص":
        for line in lines:
            line = line.strip()
            if any(line.startswith(kw) for kw in NEIGHBORHOOD_KEYWORDS):
                if 3 <= len(line) <= MAX_NEIGHBORHOOD_LEN * 2:
                    candidate = clean_neighborhood(line)
                    if candidate != "نامشخص":
                        neighborhood = candidate
                        break

    if neighborhood == "نامشخص":
        pattern = r'((?:خ|بلوار|خیابان|کوچه|میدان)[ \t]+[\u0600-\u06FF \t]{2,25}?)(?:[ \t]*[،,]|[ \t]*\d|[ \t]*$)'
        matches = re.findall(pattern, page_text)
        for match in matches:
            candidate = clean_neighborhood(match.strip())
            if candidate != "نامشخص" and len(candidate) >= 4:
                neighborhood = candidate
                break

    return address, neighborhood


def get_amenities(page_text):
    elevator = (0 if ("آسانسور ندارد" in page_text or "فاقد آسانسور" in page_text)
                else 1 if "آسانسور" in page_text else 0)
    parking  = (0 if ("پارکینگ ندارد" in page_text or "فاقد پارکینگ" in page_text)
                else 1 if "پارکینگ" in page_text else 0)
    storage  = (0 if ("انباری ندارد" in page_text or "فاقد انباری" in page_text)
                else 1 if "انباری" in page_text else 0)
    return elevator, parking, storage


try:
    driver = create_driver()
except RuntimeError as e:
    print(e)
    exit()

data          = []
deleted_ads   = 0
error_ads     = 0
deleted_links = []

# مرورگر بعد از تعداد زیادی صفحه کرش می‌کنه
RESTART_EVERY           = 150
MAX_CONSECUTIVE_ERRORS  = 4
MAX_RETRIES_PER_LINK    = 2
consecutive_errors      = 0
retry_count_for_link    = 0

try:
    i = 0
    while i < len(links):
        link = links[i]

        progress = f"[{i+1:>{len(str(len(links)))}}/{len(links)}]"

        if i > 0 and i % RESTART_EVERY == 0:
            print(f"\n{Fore.CYAN}ری‌استارت پیشگیرانه‌ی مرورگر بعد از {RESTART_EVERY} لینک...{Style.RESET_ALL}")
            try:
                driver.quit()
            except Exception:
                pass
            driver = create_driver()
            consecutive_errors = 0

        print(f"{Fore.CYAN}{progress}{Style.RESET_ALL} در حال بررسی...", end="\r", flush=True)

        try:
            driver.get(link)

            try:
                WebDriverWait(driver, 10).until(
                    EC.presence_of_element_located((By.TAG_NAME, "h1"))
                )
            except Exception:
                time.sleep(3)

            page_text = driver.find_element(By.TAG_NAME, "body").text

            DELETED_PHRASES = [
                "این آگهی حذف شده است",
                "این صفحه حذف شده یا وجود ندارد",
            ]
            if any(phrase in page_text for phrase in DELETED_PHRASES):
                deleted_ads += 1
                deleted_links.append(link)
                print(f"{Fore.YELLOW}{progress} حذف شده{Style.RESET_ALL}" + " " * 20)
                consecutive_errors = 0
                retry_count_for_link = 0
                i += 1
                continue

            if "ودیعه" in page_text and "قیمت کل" not in page_text:
                print(f"{Fore.YELLOW}{progress} رهن/اجاره{Style.RESET_ALL}" + " " * 20)
                consecutive_errors = 0
                retry_count_for_link = 0
                i += 1
                continue

            title                      = get_title(driver)
            area, year, rooms          = get_top_features(driver)
            price                      = get_text_feature(driver, "قیمت کل")
            price_per_meter            = get_text_feature(driver, "قیمت هر متر")
            floor                      = get_text_feature(driver, "طبقه")
            address, neighborhood      = get_address_and_neighborhood(page_text)
            elevator, parking, storage = get_amenities(page_text)

            print(f"{Fore.GREEN}{progress} {neighborhood}{Style.RESET_ALL}" + " " * 20)

            data.append({
                "لینک":             link,
                "عنوان":            title,
                "آدرس":             address,
                "محله":             neighborhood,
                "قیمت کل":         price,
                "قیمت هر متر":     price_per_meter,
                "متراژ":           area,
                "سال ساخت":        year,
                "تعداد اتاق":      rooms,
                "طبقه":            floor,
                "آسانسور":         elevator,
                "پارکینگ":         parking,
                "انباری":          storage,
                "آخرین بروزرسانی": pd.Timestamp.now(),
            })

            consecutive_errors = 0
            retry_count_for_link = 0
            i += 1

        except Exception as e:
            error_ads += 1
            consecutive_errors += 1
            err_msg = str(e).splitlines()[0][:60]
            print(f"{Fore.RED}{progress} خطا: {err_msg}{Style.RESET_ALL}" + " " * 10)

            if consecutive_errors >= MAX_CONSECUTIVE_ERRORS and retry_count_for_link < MAX_RETRIES_PER_LINK:
                print(f"{Fore.MAGENTA}{MAX_CONSECUTIVE_ERRORS} خطای پشت‌سرهم - احتمال کرش مرورگر. ری‌استارت...{Style.RESET_ALL}")
                try:
                    driver.quit()
                except Exception:
                    pass
                driver = create_driver()
                consecutive_errors = 0
                retry_count_for_link += 1
            else:
                retry_count_for_link = 0
                i += 1

finally:
    driver.quit()
    print("\nمرورگر بسته شد.")


elapsed = time.time() - start_time

print("\n" + "=" * 50)
print(f"آگهی‌های ذخیره شده : {len(data)}")
print(f"آگهی‌های حذف شده  : {deleted_ads}")
print(f"خطاها              : {error_ads}")
print(f"زمان اجرا       : {elapsed:.2f} ثانیه")
print("=" * 50)

new_df = pd.DataFrame(data)

if os.path.exists(LIVE_ADS_FILE):
    try:
        old_live_df = pd.read_csv(LIVE_ADS_FILE)
    except Exception:
        old_live_df = pd.DataFrame()
else:
    old_live_df = pd.DataFrame()

if not old_live_df.empty and "لینک" in old_live_df.columns and deleted_links:
    before_prune = len(old_live_df)
    old_live_df = old_live_df[~old_live_df["لینک"].astype(str).isin(deleted_links)]
    pruned = before_prune - len(old_live_df)
    if pruned:
        print(f"{pruned} آگهی حذف‌شده از live_ads.csv قبلی هم پاک شد.")

if old_live_df.empty:
    merged_df = new_df
elif new_df.empty:
    merged_df = old_live_df
else:
    merged_df = pd.concat([old_live_df, new_df], ignore_index=True)

if merged_df.empty:
    print("هیچ آگهی‌ای (نه قدیم نه جدید) وجود نداره - live_ads.csv خالی می‌مونه.")
else:
    if "لینک" in merged_df.columns:
        merged_df["لینک"] = merged_df["لینک"].astype(str).str.strip().str.split("?").str[0]
        merged_df = merged_df.drop_duplicates(subset="لینک", keep="last")

    merged_df.to_csv(LIVE_ADS_FILE, index=False, encoding="utf-8-sig")
    print(f"{len(merged_df)} آگهی در live_ads.csv ذخیره شد "
          f"({len(new_df)} جدید/به‌روزشده + {len(old_live_df)} قدیمی، بعد از حذف تکراری).")

    print("\nتوزیع محله‌ها:")
    print(merged_df["محله"].value_counts().head(15).to_string())
    unknown_pct = (merged_df["محله"] == "نامشخص").sum() / len(merged_df) * 100
    print(f"\nنامشخص: {unknown_pct:.1f}٪ از آگهی‌ها")
