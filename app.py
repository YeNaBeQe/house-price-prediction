import os
import re
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import folium
from streamlit_folium import st_folium


st.set_page_config(
    page_title="سامانه هوشمند قیمت‌گذاری آپارتمان شاهرود",
    layout="wide",
    initial_sidebar_state="collapsed"
)


st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=Vazirmatn:wght@300;400;500;700&display=swap');

html, body, [data-testid="stAppViewContainer"] {
    direction: rtl;
    text-align: right;
    font-family: 'Vazirmatn', Tahoma, sans-serif;
    background: #f0f4f8;
}

[data-testid="stMarkdownContainer"],
[data-testid="stMarkdownContainer"] p,
[data-testid="stMarkdownContainer"] div,
[data-testid="stMarkdown"] {
    direction: rtl !important;
    text-align: right !important;
}

[data-testid="stVerticalBlock"],
[data-testid="stHorizontalBlock"],
[data-testid="stMetric"],
[data-testid="stMetricLabel"],
[data-testid="stMetricValue"],
[data-testid="stWidgetLabel"],
[data-testid="stWidgetLabel"] p {
    direction: rtl !important;
    text-align: right !important;
}

[data-testid="stMarkdownContainer"] div.site-header,
[data-testid="stMarkdownContainer"] div.site-header *,
[data-testid="stMarkdownContainer"] div.stat-card,
[data-testid="stMarkdownContainer"] div.stat-card * {
    text-align: center !important;
}

.block-container {
    padding-top: 1.5rem;
    max-width: 1300px;
}

h1, h2, h3 {
    font-family: 'Vazirmatn', Tahoma, sans-serif;
}

.site-header {
    background: linear-gradient(135deg, #0d47a1 0%, #1976d2 50%, #42a5f5 100%);
    border-radius: 20px;
    padding: 35px 30px;
    text-align: center;
    color: white;
    margin-bottom: 25px;
    box-shadow: 0 8px 32px rgba(13, 71, 161, 0.3);
}

.site-header h1 {
    color: white;
    font-size: 32px;
    font-weight: 700;
    margin: 0 0 10px 0;
}

.site-header p {
    color: rgba(255,255,255,0.9);
    font-size: 16px;
    margin: 0;
}

.stat-card {
    background: white;
    border-radius: 16px;
    padding: 20px;
    text-align: center;
    box-shadow: 0 4px 20px rgba(0,0,0,0.08);
    border-top: 4px solid #1565C0;
    height: 100%;
}

.stat-card .stat-value {
    font-size: 28px;
    font-weight: 700;
    color: #1565C0;
    direction: ltr;
}

.stat-card .stat-label {
    font-size: 14px;
    color: #666;
    margin-top: 5px;
}

.st-key-property_input_form {
    background: linear-gradient(135deg, #0d47a1 0%, #1976d2 50%, #42a5f5 100%);
    border-radius: 20px;
    padding: 30px 25px 15px 25px;
    margin-bottom: 20px;
    box-shadow: 0 8px 32px rgba(13, 71, 161, 0.3);
}

.st-key-property_input_form label,
.st-key-property_input_form p,
.st-key-property_input_form span,
.st-key-property_input_form h4 {
    color: white !important;
}

.st-key-property_input_form [data-baseweb="select"] > div,
.st-key-property_input_form input {
    background-color: white !important;
    border-radius: 8px !important;
}

.st-key-property_input_form [data-testid="stTooltipHoverTarget"] svg {
    color: white !important;
}

.stButton > button {
    width: 100%;
    height: 60px;
    background: linear-gradient(135deg, #1565C0, #1976d2);
    color: white;
    border: none;
    border-radius: 14px;
    font-size: 20px;
    font-weight: 700;
    font-family: 'Vazirmatn', Tahoma, sans-serif;
    cursor: pointer;
    transition: all 0.3s ease;
    box-shadow: 0 4px 15px rgba(21, 101, 192, 0.4);
    letter-spacing: 1px;
}

.stButton > button:hover {
    background: linear-gradient(135deg, #0D47A1, #1565C0);
    box-shadow: 0 6px 20px rgba(21, 101, 192, 0.5);
    transform: translateY(-2px);
}

div[data-testid="stMetric"] {
    background: white;
    border-radius: 14px;
    padding: 18px;
    box-shadow: 0 4px 16px rgba(0,0,0,0.08);
    border-bottom: 3px solid #1565C0;
}

div[data-testid="stMetricValue"] {
    font-size: 24px !important;
    color: #1565C0 !important;
    font-weight: 700 !important;
    direction: ltr;
}

div[data-testid="stMetricLabel"] {
    font-size: 14px !important;
    color: #555 !important;
}

.result-card {
    background: linear-gradient(135deg, #e3f2fd, #f8fdff);
    border: 2px solid #1565C0;
    border-radius: 18px;
    padding: 25px;
    margin: 20px 0;
    box-shadow: 0 6px 24px rgba(21, 101, 192, 0.15);
}

.result-price {
    font-size: 36px;
    font-weight: 700;
    color: #0d47a1;
    text-align: center;
    direction: ltr;
}

.result-label {
    font-size: 16px;
    color: #555;
    text-align: center;
    margin-top: 5px;
}

.ad-card {
    background: white;
    border-radius: 16px;
    padding: 22px;
    margin-bottom: 16px;
    box-shadow: 0 4px 20px rgba(0,0,0,0.08);
    border-right: 5px solid #1565C0;
    transition: transform 0.2s ease, box-shadow 0.2s ease;
    direction: rtl !important;
    text-align: right !important;
}

.ad-card:hover {
    transform: translateY(-3px);
    box-shadow: 0 8px 30px rgba(0,0,0,0.12);
}

.ad-title {
    font-size: 18px;
    font-weight: 700;
    color: #1a1a1a;
    margin-bottom: 12px;
    direction: rtl !important;
    text-align: right !important;
}

.ad-detail {
    display: inline-block;
    background: #f0f4f8;
    border-radius: 8px;
    padding: 5px 10px;
    margin: 3px;
    font-size: 13px;
    color: #444;
    direction: rtl !important;
}

.badge {
    display: inline-block;
    padding: 4px 12px;
    border-radius: 20px;
    font-size: 12px;
    font-weight: 600;
    margin: 2px;
}

.badge-green {
    background: #e8f5e9;
    color: #2e7d32;
}

.section-title {
    font-size: 22px;
    color: #1565C0;
    font-weight: 700;
    margin: 20px 0 15px 0;
    padding-right: 12px;
    border-right: 4px solid #1565C0;
    direction: rtl !important;
    text-align: right !important;
}


div[data-testid="stTabs"] [role="tab"] {
    font-family: 'Vazirmatn', Tahoma, sans-serif;
    font-size: 15px;
    font-weight: 600;
}

div[data-testid="stAlert"] {
    border-radius: 12px;
}

div[data-testid="stPlotlyChart"] {
    background: white;
    border-radius: 14px;
    padding: 10px;
    box-shadow: 0 4px 16px rgba(0,0,0,0.07);
}

.footer {
    text-align: center;
    color: #888;
    font-size: 13px;
    padding: 20px;
    margin-top: 30px;
    border-top: 1px solid #e0e0e0;
}

div[data-testid="stSlider"] {
    direction: ltr;
}

</style>
""", unsafe_allow_html=True)


CURRENT_YEAR = 1405

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH  = os.path.join(BASE_DIR, "house_price_model.pkl")
DATA_PATH   = os.path.join(BASE_DIR, "cleaned_apartments_data.csv")
LIVE_PATH   = os.path.join(BASE_DIR, "live_ads.csv")
CACHE_PATH  = os.path.join(BASE_DIR, "neighborhood_cache.csv")


@st.cache_resource(show_spinner=False)
def load_model():
    if not os.path.exists(MODEL_PATH):
        return None

    loaded = joblib.load(MODEL_PATH)

    if isinstance(loaded, dict) and "model" in loaded:
        return loaded

    return {
        "model": loaded,
        "features": None,
        "metrics": {},
        "model_name": "نامشخص (فرمت قدیمی)",
    }


def _persian_to_english_digits(text):
    if pd.isna(text):
        return text
    table = str.maketrans("۰۱۲۳۴۵۶۷۸۹", "0123456789")
    return str(text).translate(table)


def _extract_number(text):
    if pd.isna(text):
        return None
    text = _persian_to_english_digits(text)
    text = str(text).replace(",", "").replace("،", "").replace("٬", "")
    nums = re.findall(r"\d+", text)
    return int(nums[0]) if nums else None


def _extract_floor(text):
    if pd.isna(text):
        return None
    text = str(text)
    if len(text) > 60:
        return None
    if "همکف" in text:
        return 0
    return _extract_number(text)


@st.cache_data(show_spinner=False)
def load_dataset():
    if not os.path.exists(DATA_PATH):
        return pd.DataFrame()
    return pd.read_csv(DATA_PATH)


@st.cache_data(show_spinner=False)
def load_live_ads():
    if not os.path.exists(LIVE_PATH):
        return pd.DataFrame()
    df = pd.read_csv(LIVE_PATH)
    if "لینک" in df.columns:
        df = df.drop_duplicates(subset="لینک")
    return df


@st.cache_data(show_spinner=False)
def load_neighborhood_cache():
    if not os.path.exists(CACHE_PATH):
        return pd.DataFrame()
    return pd.read_csv(CACHE_PATH)


@st.cache_data(show_spinner=False)
def build_map_dataframe(live_df: pd.DataFrame, cache_df: pd.DataFrame) -> pd.DataFrame:
    if live_df.empty or cache_df.empty:
        return pd.DataFrame()

    df = live_df.copy()
    df["قیمت کل (عدد)"] = df["قیمت کل"].apply(_extract_number)
    df["متراژ (عدد)"]  = df["متراژ"].apply(_extract_number)
    df = df.dropna(subset=["قیمت کل (عدد)", "متراژ (عدد)"])
    df = df[df["متراژ (عدد)"] > 0]
    df["قیمت هر متر (عدد)"] = (df["قیمت کل (عدد)"] / df["متراژ (عدد)"]).round(0)

    lat_map = dict(zip(cache_df["خیابان"], cache_df["lat"]))
    lng_map = dict(zip(cache_df["خیابان"], cache_df["lng"]))
    df["lat"] = df["محله"].map(lat_map)
    df["lng"] = df["محله"].map(lng_map)
    df = df.dropna(subset=["lat", "lng"])

    # آگهی‌های یک خیابون روی هم نیفتن
    rng = np.random.default_rng(42)
    jitter_deg = 0.0015
    df["lat"] = df["lat"] + rng.uniform(-jitter_deg, jitter_deg, size=len(df))
    df["lng"] = df["lng"] + rng.uniform(-jitter_deg, jitter_deg, size=len(df))

    return df


def _price_to_color(ppm: float, low: float, high: float) -> str:
    if high <= low:
        ratio = 0.5
    else:
        ratio = (ppm - low) / (high - low)
        ratio = min(max(ratio, 0.0), 1.0)
    r = int(255 * ratio)
    g = int(200 * (1 - ratio))
    return f"#{r:02x}{g:02x}40"


with st.spinner("در حال بارگذاری مدل و داده‌ها..."):
    model   = load_model()
    dataset = load_dataset()
    live_ads = load_live_ads()
    neighborhood_cache = load_neighborhood_cache()


st.markdown("""
<div class="site-header">
    <h1>سامانه هوشمند تخمین قیمت آپارتمان شاهرود</h1>
    <p>با استفاده از یادگیری ماشین، قیمت منصفانه ملک خود را در چند ثانیه بدانید</p>
</div>
""", unsafe_allow_html=True)


if model is None:
    st.error("فایل مدل یافت نشد. لطفاً ابتدا train_model.py را اجرا کنید.")
    st.stop()

if dataset.empty:
    st.error("فایل داده‌های پاک‌شده یافت نشد. لطفاً ابتدا clean_data.py را اجرا کنید.")
    st.stop()


total_ads    = len(dataset)

st.markdown(f"""
<div class="stat-card">
    <div class="stat-value">{total_ads:,}</div>
    <div class="stat-label">کل آگهی‌های آرشیو</div>
</div>
""", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)


tab1, tab2 = st.tabs([
    "تخمین قیمت",
    "نقشه‌ی قیمت‌ها",
])


with tab1:

    st.markdown(
        '<div class="section-title">مشخصات ملک را وارد کنید</div>',
        unsafe_allow_html=True
    )

    with st.container(key="property_input_form"):

        col_left, col_right = st.columns(2, gap="large")

        with col_left:

            area = st.number_input(
                "متراژ (متر مربع)",
                min_value=30,
                max_value=500,
                value=100,
                step=5,
                help="مساحت مفید آپارتمان"
            )

            build_year = st.number_input(
                "سال ساخت (شمسی)",
                min_value=1350,
                max_value=CURRENT_YEAR,
                value=1400,
                step=1,
                help="سال احداث ساختمان"
            )

            rooms = st.selectbox(
                "تعداد اتاق خواب",
                options=[0, 1, 2, 3, 4, 5, 6],
                index=2,
                help="تعداد اتاق خواب (بدون احتساب پذیرایی)"
            )

        with col_right:

            neighborhood_options = model.get("neighborhood_categories") or ["نامشخص"]
            neighborhood_options = sorted(
                [n for n in neighborhood_options if n != "نامشخص"]
            ) + (["نامشخص"] if "نامشخص" in neighborhood_options else [])

            neighborhood = st.selectbox(
                "محله",
                options=neighborhood_options,
                index=0,
                help="اگه محله‌ی دقیق ملکت تو لیست نبود، «نامشخص» رو انتخاب کن"
            )

            floor = st.number_input(
                "طبقه",
                min_value=0,
                max_value=20,
                value=2,
                step=1,
                help="طبقه صفر = همکف"
            )

            st.markdown("#### امکانات")

            col_a, col_b, col_c = st.columns(3)

            with col_a:
                elevator = st.checkbox("آسانسور", value=True)

            with col_b:
                parking = st.checkbox("پارکینگ", value=True)

            with col_c:
                storage = st.checkbox("انباری", value=True)

    building_age = max(0, CURRENT_YEAR - build_year)

    st.markdown("<br>", unsafe_allow_html=True)

    predict_button = st.button("محاسبه قیمت آپارتمان", use_container_width=True)


    if predict_button:

        room_to_area_ratio = rooms / area if area else 0

        sample = pd.DataFrame({
            "متراژ (عدد)":            [area],
            "سن بنا":                 [building_age],
            "تعداد اتاق (عدد)":       [rooms],
            "طبقه (عدد)":             [floor],
            "آسانسور":                [int(elevator)],
            "پارکینگ":                [int(parking)],
            "انباری":                 [int(storage)],
            "نسبت اتاق به متراژ":     [room_to_area_ratio],
        })

        if model.get("neighborhood_encoding_type") == "target_encoding":
            encoding_map = model.get("neighborhood_target_encoding", {})
            global_mean  = model.get("neighborhood_global_mean", 0)
            encoded_col  = model.get("encoded_neighborhood_col", "محله_کد_قیمت")
            sample[encoded_col] = [encoding_map.get(neighborhood, global_mean)]

        elif model.get("uses_neighborhood") and model.get("neighborhood_features"):
            for col in model["neighborhood_features"]:
                sample[col] = 0
            selected_col = f"محله_{neighborhood}"
            if selected_col in sample.columns:
                sample[selected_col] = 1

        if model.get("features"):
            sample = sample.reindex(columns=model["features"], fill_value=0)

        try:
            raw_pred = model["model"].predict(sample)[0]
            if model.get("target_transform") == "log1p":
                predicted_price = np.expm1(raw_pred)
            else:
                predicted_price = raw_pred
        except Exception as e:
            st.error(f"خطا در پیش‌بینی: {e}")
            st.stop()


        price_per_meter = predicted_price / area

        DEFAULT_ERROR_PCT = 15.0
        err_pct = model.get("metrics", {}).get("err_pct", DEFAULT_ERROR_PCT)
        error_fraction = err_pct / 100

        price_low  = predicted_price * (1 - error_fraction)
        price_high = predicted_price * (1 + error_fraction)

        model_max_price = model.get("model_max_price")

        st.markdown("---")
        st.markdown(
            '<div class="section-title">نتیجه تخمین قیمت</div>',
            unsafe_allow_html=True
        )

        st.markdown(f"""
        <div class="result-card">
            <div class="result-price">{predicted_price:,.0f} تومان</div>
            <div class="result-label">قیمت تقریبی کل ملک</div>
            <hr style="margin: 15px 0; border-color: #c5d8f5;">
            <div style="text-align:center; color:#555; font-size:14px;">
                بازه تخمین (±{err_pct:.1f}٪، بر اساس خطای واقعی مدل):
                <span style="color:#1565C0; font-weight:700;">{price_low:,.0f}</span>
                تا
                <span style="color:#1565C0; font-weight:700;">{price_high:,.0f}</span>
                تومان
            </div>
        </div>
        """, unsafe_allow_html=True)

        r1, r2 = st.columns(2)

        with r1:
            st.metric("قیمت کل", f"{predicted_price:,.0f} تومان")

        with r2:
            st.metric("قیمت هر متر", f"{price_per_meter:,.0f} تومان")

        st.success("مدل با موفقیت قیمت تقریبی این ملک را محاسبه کرد.")

        if model_max_price and predicted_price > model_max_price * 0.85:
            st.warning(
                "توجه: مدل بیشتر برای املاک با قیمت معمول بازار (تا حدود "
                f"{model_max_price:,.0f} تومان) آموزش دیده، چون داده‌ی کافی برای "
                "املاک خیلی لوکس در دسترس نبود. برای این تخمین (که نزدیک یا "
                "بالاتر از این سقفه)، دقت مدل ممکنه کمتر از حالت معمول باشه."
            )


        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown(
            '<div class="section-title">مشابه‌ترین آگهی‌های فعال شاهرود</div>',
            unsafe_allow_html=True
        )

        if live_ads.empty:
            st.warning("هیچ آگهی فعالی برای مقایسه وجود ندارد. لطفاً ابتدا get_links.py و get_details.py را اجرا کنید.")
        else:
            ads = live_ads.copy()

            ads["محله"] = ads["محله"].fillna("نامشخص")

            if not dataset.empty and "محله" in dataset.columns and "محله واقعی" in dataset.columns:
                street_to_real = (
                    dataset.dropna(subset=["محله", "محله واقعی"])
                    .drop_duplicates(subset="محله")
                    .set_index("محله")["محله واقعی"]
                )
                ads["محله واقعی"] = ads["محله"].map(street_to_real).fillna("نامشخص")
            else:
                ads["محله واقعی"] = ads["محله"]

            ads["متراژ (عدد)"]      = ads["متراژ"].apply(_extract_number)      if "متراژ"      in ads.columns else None
            ads["سال ساخت (عدد)"]   = ads["سال ساخت"].apply(_extract_number)   if "سال ساخت"   in ads.columns else None
            ads["تعداد اتاق (عدد)"] = ads["تعداد اتاق"].apply(_extract_number) if "تعداد اتاق" in ads.columns else None
            ads["طبقه (عدد)"]       = ads["طبقه"].apply(_extract_floor)       if "طبقه"       in ads.columns else None

            numeric_cols = [
                "متراژ (عدد)",
                "سال ساخت (عدد)",
                "تعداد اتاق (عدد)",
                "طبقه (عدد)",
                "آسانسور",
                "پارکینگ",
                "انباری",
            ]

            for col in numeric_cols:
                if col in ads.columns:
                    ads[col] = pd.to_numeric(ads[col], errors="coerce").fillna(0)
                else:
                    ads[col] = 0

            ads["سن بنا"] = (CURRENT_YEAR - ads["سال ساخت (عدد)"]).clip(lower=0)

            score = pd.Series(100.0, index=ads.index)

            score -= (abs(ads["متراژ (عدد)"] - area)          / max(area, 1))     * 35
            score -= (abs(ads["سن بنا"]       - building_age) / 30)               * 15
            score -= abs(ads["تعداد اتاق (عدد)"] - rooms)                         * 12
            score -= abs(ads["طبقه (عدد)"]    - floor)                            *  6
            score -= (ads["آسانسور"] != int(elevator)).astype(int)                *  8
            score -= (ads["پارکینگ"] != int(parking) ).astype(int)                *  8
            score -= (ads["انباری"]  != int(storage) ).astype(int)                *  8

            score += (ads["محله واقعی"] == neighborhood).astype(int) * 15

            score = score.clip(0, 100)
            ads["شباهت"] = score.round(1)

            similar_ads = (
                ads
                .drop_duplicates(subset="لینک")
                .sort_values(by="شباهت", ascending=False)
                .head(3)
            )

            if similar_ads.empty:
                st.warning("آگهی مشابهی یافت نشد.")
            else:
                for rank, (_, row) in enumerate(similar_ads.iterrows(), start=1):

                    facs = []
                    if int(row.get("آسانسور", 0)) == 1:
                        facs.append("آسانسور")
                    if int(row.get("پارکینگ", 0)) == 1:
                        facs.append("پارکینگ")
                    if int(row.get("انباری", 0)) == 1:
                        facs.append("انباری")

                    fac_html = " ".join(
                        f'<span class="badge badge-green">{f}</span>'
                        for f in facs
                    ) if facs else '<span style="color:#999">بدون امکانات</span>'

                    if "قیمت کل (عدد)" in row and pd.notna(row.get("قیمت کل (عدد)")) and row.get("قیمت کل (عدد)") > 0:
                        price_str = f"{int(row['قیمت کل (عدد)']):,} تومان"
                    elif "قیمت کل" in row and pd.notna(row.get("قیمت کل")):
                        price_str = str(row["قیمت کل"])
                    else:
                        price_str = "نامشخص"

                    link_html = ""
                    if "لینک" in row and pd.notna(row.get("لینک")):
                        link_html = f'<a href="{row["لینک"]}" target="_blank" style="color:#1565C0; font-weight:600; text-decoration:none;">مشاهده آگهی در دیوار</a>'

                    st.markdown(f"""
                    <div class="ad-card">
                        <div class="ad-title">
                            #{rank} - {row.get('عنوان', 'بدون عنوان')}
                        </div>
                        <div style="margin-bottom:10px;">
                            <span class="ad-detail">{row.get('محله واقعی', row.get('محله','نامشخص'))}</span>
                            <span class="ad-detail">{int(row.get('متراژ (عدد)',0))} متر</span>
                            <span class="ad-detail">{int(row.get('تعداد اتاق (عدد)',0))} اتاق</span>
                            <span class="ad-detail">{int(row.get('سال ساخت (عدد)',0))}</span>
                            <span class="ad-detail">طبقه {int(row.get('طبقه (عدد)',0))}</span>
                        </div>
                        <div style="margin-bottom:10px;">{fac_html}</div>
                        <div style="font-size:16px; font-weight:700; color:#0d47a1;">
                            {price_str}
                        </div>
                        <div style="margin-top:10px;">{link_html}</div>
                    </div>
                    """, unsafe_allow_html=True)


with tab2:
    st.markdown("### نقشه‌ی قیمت آگهی‌های فعال شاهرود")
    st.caption(
        "هر نقطه یک آگهی فعاله؛ رنگ نقطه بر اساس قیمت هر متر اون آگهیه - "
        "سبز یعنی ارزون‌تر، قرمز یعنی گرون‌تر نسبت به بقیه‌ی آگهی‌های روی نقشه. "
        "چون موقعیت جغرافیایی در سطح خیابون (نه ملک) تعیین شده، ممکنه چندتا آگهی "
        "توی یه خیابون خیلی نزدیک هم دیده بشن."
    )

    map_df = build_map_dataframe(live_ads, neighborhood_cache)

    if map_df.empty:
        st.warning(
            "داده‌ی کافی برای نمایش نقشه پیدا نشد. مطمئن شوید live_ads.csv و "
            "neighborhood_cache.csv در کنار برنامه موجودند."
        )
    else:
        col_f1, col_f2 = st.columns(2)
        with col_f1:
            price_range = st.slider(
                "بازه‌ی قیمت کل (میلیارد تومان)",
                min_value=0.0,
                max_value=float(np.ceil(map_df["قیمت کل (عدد)"].max() / 1_000_000_000)),
                value=(0.0, float(np.ceil(map_df["قیمت کل (عدد)"].max() / 1_000_000_000))),
                step=0.5,
            )
        with col_f2:
            neighborhoods_available = sorted(map_df["محله"].dropna().unique().tolist())
            selected_neighborhoods = st.multiselect(
                "فیلتر محله (خالی = همه)", neighborhoods_available
            )

        filtered = map_df[
            (map_df["قیمت کل (عدد)"] >= price_range[0] * 1_000_000_000)
            & (map_df["قیمت کل (عدد)"] <= price_range[1] * 1_000_000_000)
        ]
        if selected_neighborhoods:
            filtered = filtered[filtered["محله"].isin(selected_neighborhoods)]

        st.markdown(f"**{len(filtered):,} آگهی روی نقشه نمایش داده می‌شه.**")

        if filtered.empty:
            st.info("با این فیلترها هیچ آگهی‌ای پیدا نشد.")
        else:
            ppm_low  = filtered["قیمت هر متر (عدد)"].quantile(0.05)
            ppm_high = filtered["قیمت هر متر (عدد)"].quantile(0.95)

            fmap = folium.Map(
                location=[36.41, 54.965],
                zoom_start=13,
                tiles="CartoDB positron",
            )

            for _, r in filtered.iterrows():
                popup_html = (
                    f"<b>{r.get('عنوان', 'بدون عنوان')}</b><br>"
                    f"{r.get('محله', 'نامشخص')}<br>"
                    f"{int(r['متراژ (عدد)'])} متر<br>"
                    f"{int(r['قیمت کل (عدد)']):,} تومان<br>"
                    f"({int(r['قیمت هر متر (عدد)']):,} تومان/متر)<br>"
                    f"<a href='{r.get('لینک', '#')}' target='_blank'>مشاهده در دیوار</a>"
                )
                folium.CircleMarker(
                    location=[r["lat"], r["lng"]],
                    radius=7,
                    color=_price_to_color(r["قیمت هر متر (عدد)"], ppm_low, ppm_high),
                    fill=True,
                    fill_opacity=0.85,
                    weight=1,
                    popup=folium.Popup(popup_html, max_width=250),
                ).add_to(fmap)

            st_folium(fmap, width=1100, height=560, returned_objects=[])


st.markdown("""
<div class="footer">
    سامانه هوشمند تخمین قیمت آپارتمان شاهرود &nbsp;|&nbsp; پروژه کارشناسی &nbsp;|&nbsp;
    Powered by Machine Learning & Streamlit
</div>
""", unsafe_allow_html=True)
