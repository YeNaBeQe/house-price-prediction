import time
import os
import pandas as pd
from datetime import datetime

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


URL         = "https://divar.ir/s/shahroud/buy-apartment"
CITY        = "shahroud"
OUTPUT_FILE = "apartment_links.csv"   

INITIAL_WAIT = 5
SCROLL_PAUSE = 3
MAX_STEPS    = 500
MAX_NO_NEW   = 3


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


def close_map(driver):
    selectors = [
        "//button[contains(text(),'بستن نقشه')]",
        "//button[contains(text(),'بستن')]",
        "//button[contains(@class,'map-toggle')]",
        "//button[contains(@class,'close-map')]",
    ]
    for xpath in selectors:
        try:
            btn = WebDriverWait(driver, 4).until(
                EC.element_to_be_clickable((By.XPATH, xpath))
            )
            btn.click()
            time.sleep(1.5)
            return True
        except Exception:
            continue
    return False


def click_load_more(driver):
    selectors = [
        "//button[contains(text(),'آگهی‌های بیشتر')]",
        "//button[contains(text(),'بیشتر')]",
        "//a[contains(text(),'آگهی‌های بیشتر')]",
        "//*[contains(@class,'load-more')]",
        "//*[contains(@class,'post-list__load-more')]",
        "//*[contains(@class,'kt-button') and contains(text(),'بیشتر')]",
    ]
    for xpath in selectors:
        try:
            btn = WebDriverWait(driver, 2).until(
                EC.presence_of_element_located((By.XPATH, xpath))
            )
            driver.execute_script(
                "arguments[0].scrollIntoView({block:'center'});", btn
            )
            time.sleep(0.8)
            WebDriverWait(driver, 3).until(
                EC.element_to_be_clickable((By.XPATH, xpath))
            ).click()
            time.sleep(2)
            return True
        except Exception:
            continue
    return False


def load_existing_links(filepath):
    if not os.path.exists(filepath):
        return set()
    try:
        df = pd.read_csv(filepath)
        existing = set(df["لینک"].dropna().astype(str))
        print(f"{len(existing)} لینک قبلی از فایل خوانده شد.")
        return existing
    except Exception:
        return set()


def save_new_links(filepath, new_links, city):
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    rows = [
        {"لینک": link, "تاریخ استخراج": now, "شهر": city}
        for link in sorted(new_links)
    ]

    df_new = pd.DataFrame(rows)

    if not os.path.exists(filepath):
        df_new.to_csv(filepath, index=False, encoding="utf-8-sig")
    else:
        df_new.to_csv(filepath, mode="a", header=False,
                      index=False, encoding="utf-8-sig")


def scrape_links(driver, existing_links):

    all_links      = set(existing_links)
    new_links      = set()
    previous_count = 0
    no_new_count   = 0
    last_ad_el     = None

    for step in range(MAX_STEPS):

        suggested_y = float("inf")
        try:
            suggested_section = driver.find_element(
                By.XPATH,
                "//*[contains(text(),'آگهی‌های پیشنهادی')]"
            )
            suggested_y = suggested_section.location["y"]
        except Exception:
            pass

        elements = driver.find_elements(By.TAG_NAME, "a")

        if last_ad_el is not None:
            try:
                last_index = elements.index(last_ad_el)
                elements   = elements[last_index + 1:]
            except ValueError:
                pass

        ad_elements = []

        for el in elements:
            try:
                href = el.get_attribute("href")
                if (
                    href
                    and href.startswith("https://divar.ir/v/")
                    and el.location["y"] < suggested_y
                ):
                    clean = href.split("?")[0]
                    ad_elements.append(el)
                    if clean not in all_links:
                        all_links.add(clean)
                        new_links.add(clean)
            except Exception:
                continue

        if ad_elements:
            last_ad_el = ad_elements[-1]

        current_count = len(new_links)
        added         = current_count - previous_count

        if current_count == previous_count:
            no_new_count += 1
        else:
            no_new_count = 0

        previous_count = current_count

        clicked = click_load_more(driver)

        added_str  = f"+{added}" if added > 0 else " 0"
        click_icon = f"{Fore.GREEN}+{Style.RESET_ALL}" if clicked else "  "
        no_new_color = Fore.YELLOW if no_new_count > 0 else Fore.GREEN
        status_line = (
            f"{click_icon} مرحله {step + 1:>3} | "
            f"لینک‌های یکتا: {current_count:>4} ({added_str:>3}) | "
            f"{no_new_color}بدون‌جدید: {no_new_count}/{MAX_NO_NEW}{Style.RESET_ALL}"
        )
        print(status_line + " " * 15, end="\r", flush=True)

        if last_ad_el is not None:
            try:
                driver.execute_script(
                    "arguments[0].scrollIntoView(true);", last_ad_el
                )
            except Exception:
                last_ad_el = None

        time.sleep(SCROLL_PAUSE)

        if clicked:
            if last_ad_el is not None:
                try:
                    driver.execute_script(
                        "arguments[0].scrollIntoView(true);", last_ad_el
                    )
                except Exception:
                    last_ad_el = None
            time.sleep(SCROLL_PAUSE)

        if no_new_count >= MAX_NO_NEW:
            print(f"\n{Fore.YELLOW}چند مرحله است لینک جدیدی نمی‌آید - توقف.{Style.RESET_ALL}")
            break

        if suggested_y != float("inf") and no_new_count >= 2:
            print(f"\n{Fore.CYAN}به انتهای آگهی‌های شاهرود رسیدیم.{Style.RESET_ALL}")
            break

    print()
    return new_links


def main():

    start_time = time.time()

    print(f"\n{Fore.CYAN}{'=' * 50}")
    print("استخراج لینک‌های آگهی - دیوار شاهرود")
    print(f"{'=' * 50}{Style.RESET_ALL}")
    print(f"  شهر            : {CITY}")
    print(f"  آدرس           : {URL}")
    print(f"  توقف بعد از    : {MAX_NO_NEW} مرحله‌ی بدون لینک جدید")
    print(f"{Fore.CYAN}{'=' * 50}{Style.RESET_ALL}\n")

    old_links = load_existing_links(OUTPUT_FILE)

    try:
        driver = create_driver()
    except RuntimeError as e:
        print(e)
        return

    try:
        print(f"\nبارگذاری صفحه دیوار شاهرود...")
        driver.get(URL)

        print(f"انتظار {INITIAL_WAIT} ثانیه...")
        time.sleep(INITIAL_WAIT)

        close_map(driver)
        time.sleep(1)

        print(f"\nشروع استخراج لینک‌ها...\n")
        new_links = scrape_links(driver, old_links)

    except Exception as e:
        print(f"\nخطای کلی: {e}")
        new_links = set()

    finally:
        driver.quit()
        print("\nمرورگر بسته شد.")

    elapsed = time.time() - start_time

    print(f"\n{Fore.CYAN}{'=' * 50}")
    print("خلاصه‌ی اجرا")
    print(f"{'=' * 50}{Style.RESET_ALL}")
    print(f"  {Fore.GREEN}لینک‌های جدید این اجرا{Style.RESET_ALL}  : {len(new_links)}")
    print(f"  مجموع در فایل            : {len(old_links) + len(new_links)}")
    print(f"  زمان اجرا              : {elapsed:.1f} ثانیه")
    print(f"{Fore.CYAN}{'=' * 50}{Style.RESET_ALL}")

    if new_links:
        save_new_links(OUTPUT_FILE, new_links, CITY)
        print(f"{Fore.GREEN}{len(new_links)} لینک جدید به فایل اضافه شد.{Style.RESET_ALL}")
    else:
        print(f"{Fore.YELLOW}هیچ لینک جدیدی پیدا نشد - فایل تغییری نکرد.{Style.RESET_ALL}")


if __name__ == "__main__":
    main()
