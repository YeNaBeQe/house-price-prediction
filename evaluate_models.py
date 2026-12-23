import os
import joblib
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from datetime import datetime

from sklearn.model_selection import KFold
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score, median_absolute_error

try:
    from xgboost import XGBRegressor
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

try:
    from catboost import CatBoostRegressor
    HAS_CAT = True
except ImportError:
    HAS_CAT = False

try:
    import arabic_reshaper
    from bidi.algorithm import get_display
    HAS_FA_RESHAPE = True
except ImportError:
    HAS_FA_RESHAPE = False
    print("کتابخانه‌های arabic_reshaper و python-bidi نصب نیستن -")
    print("   متن فارسی تو نمودارها ممکنه درست نمایش داده نشه.")
    print("   نصب کن: pip install arabic-reshaper python-bidi")


def fa(text):
    if not HAS_FA_RESHAPE or text is None:
        return text
    try:
        return get_display(arabic_reshaper.reshape(str(text)))
    except Exception:
        return text


def fa_multiline(text):
    return "\n".join(fa(line) for line in str(text).split("\n"))

MODEL_PATH      = "house_price_model.pkl"
DATA_PATH       = "cleaned_apartments_data.csv"
COMPARISON_PATH = "model_comparison.csv"
OUTPUT_PDF      = "model_report.pdf"
OUTPUT_DIR      = "evaluation_plots"

RANDOM_STATE = 42
N_CV_FOLDS   = 5

os.makedirs(OUTPUT_DIR, exist_ok=True)

plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Tahoma', 'B Nazanin', 'Vazirmatn', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

COLOR_PRIMARY   = '#2E86AB'
COLOR_SECONDARY = '#A23B72'
COLOR_ACCENT    = '#F18F01'
COLOR_SUCCESS   = '#06A77D'

print("=" * 60)
print("ارزیابی جامع مدل دیپلوی‌شده")
print("=" * 60)


if not os.path.exists(MODEL_PATH):
    print(f"فایل {MODEL_PATH} پیدا نشد. اول train_model.py رو اجرا کن.")
    raise SystemExit(1)

artifact = joblib.load(MODEL_PATH)

if not (isinstance(artifact, dict) and "model" in artifact):
    print("فرمت house_price_model.pkl قدیمیه. اول train_model.py نسخه‌ی جدید رو اجرا کن.")
    raise SystemExit(1)

model_type    = artifact["model_type"]
model_name    = artifact["model_name"]
params        = artifact["params"]
final_model   = artifact["model"]
features      = artifact["features"]
saved_metrics = artifact.get("metrics", {})
model_min_price = artifact.get("model_min_price")
model_max_price = artifact.get("model_max_price")

print(f"مدل دیپلوی‌شده : {model_name}")
print(f"   پارامترها      : {params}")
print(f"   فیچرها         : {features}")
if model_min_price and model_max_price:
    print(f"   محدوده قیمتی   : {model_min_price:,} تا {model_max_price:,} تومان")
print(f"   آموزش‌دیده در   : {artifact.get('trained_at', 'نامشخص')}")
print(f"   تعداد نمونه‌ها  : {artifact.get('n_samples', '؟')}")
if artifact.get("uses_neighborhood"):
    if artifact.get("neighborhood_encoding_type") == "target_encoding":
        print(f"   محله فیچر مدله (target encoding، {len(artifact.get('neighborhood_categories', []))} دسته، "
              f"شامل «{artifact.get('neighborhood_other_label','سایر')}» برای موارد کم‌تکرار).")
    else:
        print(f"   محله فیچر مدله ({len(artifact.get('neighborhood_features', []))} دسته، "
              f"شامل «{artifact.get('neighborhood_other_label','سایر')}» برای موارد کم‌تکرار).")
else:
    print("   «محله» طبق تصمیم پروژه فیچر مدل نیست (فقط استخراج و نمایش می‌شه).")

if model_type == "xgb" and not HAS_XGB:
    print("مدل دیپلوی‌شده XGBoost هست ولی کتابخونه‌ش نصب نیست.")
    raise SystemExit(1)
if model_type == "catboost" and not HAS_CAT:
    print("مدل دیپلوی‌شده CatBoost هست ولی کتابخونه‌ش نصب نیست.")
    raise SystemExit(1)

print("\nبارگذاری داده...")
df = pd.read_csv(DATA_PATH)

if model_min_price is not None and model_max_price is not None:
    before = len(df)
    df = df[
        (df["قیمت کل (عدد)"] > model_min_price) &
        (df["قیمت کل (عدد)"] <= model_max_price)
    ].copy()
    print(f"محدودسازی به بازه‌ی قیمتی مدل: {before} -> {len(df)} نمونه")

raw_numeric_features = artifact["raw_numeric_features"]
for col in raw_numeric_features:
    df[col] = df[col].fillna(df[col].median())

df["نسبت اتاق به متراژ"] = (
    df["تعداد اتاق (عدد)"] / df["متراژ (عدد)"].replace(0, np.nan)
)
df["نسبت اتاق به متراژ"] = df["نسبت اتاق به متراژ"].fillna(
    df["نسبت اتاق به متراژ"].median()
)

if artifact.get("uses_neighborhood"):
    neighborhood_col = artifact.get("neighborhood_column", "محله واقعی")

    if neighborhood_col not in df.columns:
        print(f"ستون «{neighborhood_col}» تو {DATA_PATH} نیست ولی مدل بهش نیاز داره. "
              f"اول get_neighborhoods.py رو اجرا کن.")
        raise SystemExit(1)

    other_label      = artifact.get("neighborhood_other_label", "سایر")
    valid_categories = set(artifact.get("neighborhood_categories", []))

    df[neighborhood_col] = df[neighborhood_col].fillna("نامشخص")
    df[neighborhood_col] = df[neighborhood_col].where(
        df[neighborhood_col].isin(valid_categories), other_label
    )

    if artifact.get("neighborhood_encoding_type") == "target_encoding":
        encoding_map = artifact.get("neighborhood_target_encoding", {})
        global_mean  = artifact.get("neighborhood_global_mean", df["قیمت کل (عدد)"].mean())
        encoded_col  = artifact.get("encoded_neighborhood_col", "محله_کد_قیمت")
        df[encoded_col] = df[neighborhood_col].map(encoding_map).fillna(global_mean)
    else:
        neighborhood_dummies = pd.get_dummies(df[neighborhood_col], prefix="محله")
        neighborhood_dummies = neighborhood_dummies.reindex(
            columns=artifact["neighborhood_features"], fill_value=0
        )
        df = pd.concat([df, neighborhood_dummies], axis=1)

y = df["قیمت کل (عدد)"].copy()
X = df[features].copy()

print(f"تعداد کل نمونه‌ها: {len(df)}")


def add_target_encoding_fold_safe(train_df, apply_df, cat_col, target_col, encoded_col, smoothing=10):
    global_mean = train_df[target_col].mean()
    stats = train_df.groupby(cat_col)[target_col].agg(["mean", "count"])
    smoothed = (stats["count"] * stats["mean"] + smoothing * global_mean) / (stats["count"] + smoothing)
    return apply_df[cat_col].map(smoothed).fillna(global_mean)


def build_model(model_type, params):
    if model_type == "rf":
        return RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=-1, **params)
    elif model_type == "xgb":
        return XGBRegressor(random_state=RANDOM_STATE, n_jobs=-1, verbosity=0, **params)
    elif model_type == "catboost":
        return CatBoostRegressor(random_seed=RANDOM_STATE, verbose=0, **params)
    raise ValueError(model_type)


TARGET_TRANSFORM = artifact.get("target_transform")

print(f"\nمحاسبه پیش‌بینی‌های out-of-fold با {N_CV_FOLDS}-fold CV...")
if TARGET_TRANSFORM == "log1p":
    print("   مدل روی لگاریتم قیمت آموزش دیده؛ پیش‌بینی‌ها با expm1 به تومان واقعی برمی‌گردن.")

kf  = KFold(n_splits=N_CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
X_r = X.reset_index(drop=True)
y_r = y.reset_index(drop=True)
df_r = df.reset_index(drop=True)

IS_TARGET_ENCODING = artifact.get("neighborhood_encoding_type") == "target_encoding"
if IS_TARGET_ENCODING:
    _neigh_col    = artifact.get("neighborhood_column", "محله واقعی")
    _encoded_col  = artifact.get("encoded_neighborhood_col", "محله_کد_قیمت")
    print(f"   فیچر «{_encoded_col}» هر فولد فقط از سهم آموزشی همون فولد "
          f"دوباره ساخته می‌شه (نه از mapping ثابت کل داده) تا نشتی نداشته باشه.")

oof_pred          = np.zeros(len(y_r))
fold_r2, fold_mae = [], []

for fold_i, (train_idx, val_idx) in enumerate(kf.split(X_r), start=1):
    X_tr, X_val = X_r.iloc[train_idx].copy(), X_r.iloc[val_idx].copy()
    y_tr, y_val = y_r.iloc[train_idx], y_r.iloc[val_idx]

    if IS_TARGET_ENCODING:
        train_slice = df_r.iloc[train_idx][[_neigh_col]].copy()
        train_slice["قیمت کل (عدد)"] = y_tr.values
        X_tr[_encoded_col] = add_target_encoding_fold_safe(
            train_slice, df_r.iloc[train_idx], _neigh_col, "قیمت کل (عدد)", _encoded_col
        ).values
        X_val[_encoded_col] = add_target_encoding_fold_safe(
            train_slice, df_r.iloc[val_idx], _neigh_col, "قیمت کل (عدد)", _encoded_col
        ).values

    y_tr_fit = np.log1p(y_tr) if TARGET_TRANSFORM == "log1p" else y_tr

    fold_model = build_model(model_type, params)
    fold_model.fit(X_tr, y_tr_fit)
    pred_val_raw = fold_model.predict(X_val)

    pred_val = np.expm1(pred_val_raw) if TARGET_TRANSFORM == "log1p" else pred_val_raw
    oof_pred[val_idx] = pred_val

    r2_fold  = r2_score(y_val, pred_val)
    mae_fold = mean_absolute_error(y_val, pred_val)
    fold_r2.append(r2_fold)
    fold_mae.append(mae_fold)
    print(f"   فولد {fold_i}/{N_CV_FOLDS} -> R²={r2_fold:.3f}  MAE={mae_fold:,.0f} تومان")

residuals   = y_r.values - oof_pred
overall_r2  = r2_score(y_r, oof_pred)
overall_mae = mean_absolute_error(y_r, oof_pred)
overall_med = median_absolute_error(y_r, oof_pred)
err_pct     = overall_mae / y_r.mean() * 100

print(f"\nR² (out-of-fold)       : {overall_r2:.4f}")
print(f"MAE (out-of-fold)      : {overall_mae:,.0f} تومان")
print(f"Median AE (out-of-fold): {overall_med:,.0f} تومان")
print(f"خطای نسبی              : {err_pct:.2f}%")

fold_r2_arr  = np.array(fold_r2)
fold_mae_arr = np.array(fold_mae)
r2_mean,  r2_std  = fold_r2_arr.mean(),  fold_r2_arr.std(ddof=1)
mae_mean, mae_std = fold_mae_arr.mean(), fold_mae_arr.std(ddof=1)

print(f"\nفاصله‌ی اطمینان بین فولدها (میانگین ± انحراف معیار):")
print(f"   R²  : {r2_mean:.4f} ± {r2_std:.4f}  (بازه‌ی تقریبی: {r2_mean - r2_std:.4f} تا {r2_mean + r2_std:.4f})")
print(f"   MAE : {mae_mean:,.0f} ± {mae_std:,.0f} تومان")

pd.DataFrame([{
    "معیار": "R²", "میانگین": r2_mean, "انحراف_معیار": r2_std,
    "حد_پایین": r2_mean - r2_std, "حد_بالا": r2_mean + r2_std,
}, {
    "معیار": "MAE", "میانگین": mae_mean, "انحراف_معیار": mae_std,
    "حد_پایین": mae_mean - mae_std, "حد_بالا": mae_mean + mae_std,
}]).to_csv("fold_confidence_interval.csv", index=False, encoding="utf-8-sig")
print("فاصله‌ی اطمینان در fold_confidence_interval.csv ذخیره شد.")

def style_ax(ax, title="", xlabel="", ylabel=""):
    ax.set_title(fa(title), fontsize=13, pad=15, fontweight='bold')
    ax.set_xlabel(fa(xlabel), fontsize=10)
    ax.set_ylabel(fa(ylabel), fontsize=10)
    ax.grid(True, alpha=0.3, linestyle='--')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)


print("\nایجاد نمودارها...")

fig, ax = plt.subplots(figsize=(10, 6))
fold_labels = [fa(f"فولد {i+1}") for i in range(N_CV_FOLDS)]
bars = ax.bar(fold_labels, [m/1e9 for m in fold_mae], color=COLOR_PRIMARY, alpha=0.85, edgecolor='black')
ax.axhline(overall_mae/1e9, color=COLOR_ACCENT, linestyle='--', linewidth=2,
           label=fa(f'میانگین: {overall_mae/1e9:.2f}B'))
for bar, val in zip(bars, fold_mae):
    ax.text(bar.get_x() + bar.get_width()/2., bar.get_height(),
            f'{val/1e9:.2f}B', ha='center', va='bottom', fontsize=9)
style_ax(ax, f'MAE به تفکیک فولد - {model_name}', 'فولد', 'MAE (میلیارد تومان)')
ax.legend()
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, '01_mae_per_fold.png'), dpi=150, bbox_inches='tight')
plt.close()

fig, ax = plt.subplots(figsize=(10, 6))
bars = ax.bar(fold_labels, fold_r2, color=COLOR_SECONDARY, alpha=0.85, edgecolor='black')
ax.axhline(overall_r2, color=COLOR_ACCENT, linestyle='--', linewidth=2,
           label=fa(f'R² کلی (out-of-fold): {overall_r2:.3f}'))
for bar, val in zip(bars, fold_r2):
    ax.text(bar.get_x() + bar.get_width()/2., bar.get_height(),
            f'{val:.3f}', ha='center', va='bottom', fontsize=9)
style_ax(ax, f'R² به تفکیک فولد - {model_name}', 'فولد', 'R²')
ax.legend()
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, '02_r2_per_fold.png'), dpi=150, bbox_inches='tight')
plt.close()

fig, ax = plt.subplots(figsize=(7, 6))
ax.scatter(y_r/1e9, oof_pred/1e9, alpha=0.4, s=25, color=COLOR_PRIMARY)
lims = [min(y_r.min(), oof_pred.min())/1e9, max(y_r.max(), oof_pred.max())/1e9]
ax.plot(lims, lims, 'r--', lw=2, label=fa('ایده‌آل'))
style_ax(ax, f'{model_name}\nActual vs Predicted (out-of-fold) - R²={overall_r2:.3f}',
          'قیمت واقعی (میلیارد)', 'پیش‌بینی (میلیارد)')
ax.legend()
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, '03_actual_vs_predicted.png'), dpi=150, bbox_inches='tight')
plt.close()

fig, ax = plt.subplots(figsize=(7, 6))
ax.scatter(oof_pred/1e9, residuals/1e9, alpha=0.4, s=25, color=COLOR_ACCENT)
ax.axhline(0, color='black', linestyle='--', linewidth=1.5)
style_ax(ax, f'{model_name}\nResidual Plot (out-of-fold)', 'پیش‌بینی (میلیارد)', 'خطا (میلیارد)')
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, '04_residual_plot.png'), dpi=150, bbox_inches='tight')
plt.close()

fig, ax = plt.subplots(figsize=(7, 6))
ax.hist(residuals/1e9, bins=30, color=COLOR_SECONDARY, alpha=0.7, edgecolor='black')
ax.axvline(0, color='red', linestyle='--', linewidth=2, label=fa('صفر'))
ax.axvline(residuals.mean()/1e9, color='green', linestyle='--', linewidth=2, label=fa('میانگین خطا'))
style_ax(ax, f'{model_name}\nتوزیع خطا (out-of-fold)', 'خطا (میلیارد)', 'فراوانی')
ax.legend()
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, '05_error_distribution.png'), dpi=150, bbox_inches='tight')
plt.close()

try:
    if model_type == "catboost":
        importances = final_model.get_feature_importance()
    else:
        importances = final_model.feature_importances_

    order           = np.argsort(importances)[::-1]
    top_features    = [features[i] for i in order]
    top_importances = importances[order]

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(range(len(top_features)), top_importances, color=COLOR_SUCCESS, alpha=0.8)
    ax.set_yticks(range(len(top_features)))
    ax.set_yticklabels([fa(f) for f in top_features])
    ax.invert_yaxis()
    style_ax(ax, f'اهمیت ویژگی‌ها - {model_name}', 'اهمیت', '')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, '06_feature_importance.png'), dpi=150, bbox_inches='tight')
    plt.close()
except Exception as e:
    print(f"Feature Importance: {e}")

if os.path.exists(COMPARISON_PATH):
    try:
        comp = pd.read_csv(COMPARISON_PATH)
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))

        names = comp["مدل"].tolist()
        maes  = (comp["MAE"] / 1e9).tolist()
        bars  = axes[0].bar(names, maes, color=COLOR_PRIMARY, alpha=0.8, edgecolor='black')
        for bar, val in zip(bars, maes):
            axes[0].text(bar.get_x()+bar.get_width()/2, bar.get_height(),
                         f"{val:.2f}B", ha="center", va="bottom", fontsize=9)
        style_ax(axes[0], "مقایسه MAE بین مدل‌های آموزش‌دیده در آخرین train_model.py", "مدل", "MAE (میلیارد)")

        cv_r2  = comp["CV R²"].tolist()
        cv_std = comp["CV R² std"].tolist() if "CV R² std" in comp.columns else [0]*len(comp)
        axes[1].bar(names, cv_r2, yerr=cv_std, color=COLOR_SECONDARY, alpha=0.8,
                    edgecolor='black', capsize=5)
        style_ax(axes[1], "مقایسه CV R² بین مدل‌ها", "مدل", "CV R²")
        axes[1].set_ylim(0, 1)

        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_DIR, '07_model_comparison.png'), dpi=150, bbox_inches='tight')
        plt.close()
        print(f"نمودار مقایسه بین مدل‌ها هم از {COMPARISON_PATH} ساخته شد.")
    except Exception as e:
        print(f"نمودار مقایسه مدل‌ها: {e}")
else:
    print(f"فایل {COMPARISON_PATH} پیدا نشد - نمودار مقایسه‌ی بین‌مدلی رد شد.")

print(f"همه‌ی نمودارها در '{OUTPUT_DIR}' ذخیره شدند")

print("\n" + "=" * 60)
print("در حال محاسبه SHAP values...")
print("=" * 60)

try:
    import shap
    HAS_SHAP = True
except ImportError:
    HAS_SHAP = False
    print("کتابخونه SHAP نصب نیست. این بخش رد می‌شه.")

if HAS_SHAP:
    print(f"محاسبه SHAP برای مدل دیپلوی‌شده: {model_name}")
    if TARGET_TRANSFORM == "log1p":
        print("   چون مدل روی لگاریتم قیمت آموزش دیده، مقدارهای SHAP هم رو مقیاس")
        print("      لگاریتمی‌ان (تأثیر نسبی/درصدی)، نه تومان مستقیم. ترتیب و اهمیت")
        print("      نسبی فیچرها همچنان معتبره، فقط واحد عددشون تومان نیست.")

    try:
        X_shap = X
        explainer   = shap.TreeExplainer(final_model)
        shap_values = explainer.shap_values(X_shap)

        plt.figure(figsize=(12, 8))
        shap.summary_plot(shap_values, X_shap, feature_names=[fa(f) for f in features], show=False, max_display=15)
        plt.title(fa(f'تأثیر ویژگی‌ها بر پیش‌بینی قیمت - {model_name}'), fontsize=14, pad=20, fontweight='bold')
        plt.xlabel(fa('SHAP Value (تأثیر بر پیش‌بینی)'), fontsize=11)
        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_DIR, '08_shap_summary.png'), dpi=150, bbox_inches='tight', facecolor='white')
        plt.close()
        print("SHAP Summary Plot ذخیره شد")

        plt.figure(figsize=(10, 8))
        shap.summary_plot(shap_values, X_shap, feature_names=[fa(f) for f in features], plot_type="bar", show=False, max_display=15)
        plt.title(fa(f'میانگین تأثیر مطلق ویژگی‌ها - {model_name}'), fontsize=14, pad=20, fontweight='bold')
        plt.xlabel(fa('میانگین |SHAP Value|'), fontsize=11)
        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_DIR, '09_shap_bar.png'), dpi=150, bbox_inches='tight', facecolor='white')
        plt.close()
        print("SHAP Bar Plot ذخیره شد")

        mean_shap = np.abs(shap_values).mean(axis=0)
        feature_importance_df = pd.DataFrame({
            "ویژگی": features, "میانگین تأثیر مطلق": mean_shap
        }).sort_values("میانگین تأثیر مطلق", ascending=False)

        print("\nرتبه‌بندی ویژگی‌ها بر اساس SHAP:")
        print(feature_importance_df.to_string(index=False))

    except Exception as e:
        print(f"خطا در محاسبه SHAP: {e}")

print("\n" + "=" * 60)

print("\nایجاد گزارش PDF...")

plot_files = sorted([f for f in os.listdir(OUTPUT_DIR) if f.endswith(".png")])

with PdfPages(OUTPUT_PDF) as pdf:
    fig = plt.figure(figsize=(11, 8.5))
    ax = fig.add_subplot(111)
    ax.axis("off")

    price_scope_line = (
        f"محدوده قیمتی مدل: {model_min_price:,} تا {model_max_price:,} تومان"
        if model_min_price and model_max_price else ""
    )

    report_text = f"""
    گزارش ارزیابی مدل قیمت‌گذاری آپارتمان (مدل دیپلوی‌شده)

    پروژه: پیش‌بینی قیمت آپارتمان در شاهرود

    مدل دیپلوی‌شده: {model_name}
    پارامترها: {params}
    فیچرها: {', '.join(features)}
    {price_scope_line}
    تعداد نمونه‌ها: {len(df)}

    --- متریک‌های ذخیره‌شده هنگام آموزش (train_model.py) ---
    MAE تست         : {saved_metrics.get('mae_test', 0):,.0f} تومان
    R² تست          : {saved_metrics.get('r2_test', 0):.3f}
    CV R²           : {saved_metrics.get('cv_r2_mean', 0):.3f} ± {saved_metrics.get('cv_r2_std', 0):.3f}

    --- ارزیابی out-of-fold تازه (همین اسکریپت) ---
    MAE (out-of-fold): {overall_mae:,.0f} تومان
    R²  (out-of-fold): {overall_r2:.3f}
    خطای نسبی        : {err_pct:.2f}%

    تاریخ گزارش: {datetime.now().strftime('%Y-%m-%d %H:%M')}
    """

    ax.text(0.5, 0.7, fa_multiline(report_text), ha="center", va="top",
            fontsize=13, family="monospace",
            bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.3))

    pdf.savefig(fig, bbox_inches="tight")
    plt.close()

    for plot_file in plot_files:
        img = plt.imread(os.path.join(OUTPUT_DIR, plot_file))
        fig = plt.figure(figsize=(11, 8.5))
        ax = fig.add_subplot(111)
        ax.imshow(img)
        ax.axis("off")
        pdf.savefig(fig, bbox_inches="tight")
        plt.close()

print(f"PDF ذخیره شد: {OUTPUT_PDF}")

print("\n" + "=" * 60)
print("خلاصه نهایی")
print("=" * 60)
print(f"مدل دیپلوی‌شده     : {model_name}")
print(f"R² (out-of-fold)   : {overall_r2:.4f}")
print(f"MAE (out-of-fold)  : {overall_mae:,.0f} تومان")
print(f"Median AE          : {overall_med:,.0f} تومان")
print(f"خطای نسبی          : {err_pct:.2f}%")

print(f"\nفایل‌های تولید شده:")
print(f"  - {OUTPUT_PDF}")
for pf in plot_files:
    print(f"  - {OUTPUT_DIR}/{pf}")

print("\n" + "=" * 60)
