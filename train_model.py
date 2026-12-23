import time
import random
import pandas as pd
import numpy as np
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, KFold, StratifiedKFold
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, r2_score, median_absolute_error

try:
    from xgboost import XGBRegressor
    HAS_XGB = True
except ImportError:
    HAS_XGB = False
    print("XGBoost نصب نیست - pip install xgboost")

try:
    from catboost import CatBoostRegressor
    HAS_CAT = True
except ImportError:
    HAS_CAT = False
    print("CatBoost نصب نیست - pip install catboost")

try:
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    HAS_OPTUNA = True
except ImportError:
    HAS_OPTUNA = False
    print("optuna نصب نیست - جستجوی hyperparameter رو random search معمولی انجام می‌شه.")
    print("    برای جستجوی بیزی (معمولاً نتیجه‌ی بهتر با همون تعداد trial): pip install optuna")

RANDOM_STATE     = 42
N_CV_FOLDS       = 5
N_SEARCH_FOLDS   = 3
N_SEARCH_ITER    = 30
N_STRATIFY_BINS  = 5
TARGET_ENC_SMOOTH = 10

random.seed(RANDOM_STATE)
np.random.seed(RANDOM_STATE)

print("\nدر حال آموزش مدل‌ها...\n")

MODEL_MIN_PRICE = 1_040_000_000
MODEL_MAX_PRICE = 10_000_000_000

df = pd.read_csv("cleaned_apartments_data.csv")

before_scope = len(df)
df = df[
    (df["قیمت کل (عدد)"] > MODEL_MIN_PRICE) &
    (df["قیمت کل (عدد)"] <= MODEL_MAX_PRICE)
].copy()
print(f"محدوده قیمتی مدل: {MODEL_MIN_PRICE:,} تا {MODEL_MAX_PRICE:,} تومان")
print(f"   تعداد نمونه‌ها قبل از محدودسازی: {before_scope}  ->  بعد: {len(df)} "
      f"({before_scope - len(df)} نمونه بیرون از این بازه کنار گذاشته شد)")

df = df.reset_index(drop=True)

RAW_NUMERIC_FEATURES = [
    "متراژ (عدد)", "سن بنا", "تعداد اتاق (عدد)",
    "طبقه (عدد)", "آسانسور", "پارکینگ", "انباری",
]
for col in RAW_NUMERIC_FEATURES:
    df[col] = df[col].fillna(df[col].median())

df["نسبت اتاق به متراژ"] = (
    df["تعداد اتاق (عدد)"] / df["متراژ (عدد)"].replace(0, np.nan)
)
df["نسبت اتاق به متراژ"] = df["نسبت اتاق به متراژ"].fillna(df["نسبت اتاق به متراژ"].median())


NEIGHBORHOOD_COL         = "محله واقعی"
MIN_NEIGHBORHOOD_COUNT   = 5
OTHER_NEIGHBORHOOD_LABEL = "سایر"
ENCODED_NEIGHBORHOOD_COL = "محله_کد_قیمت"

if NEIGHBORHOOD_COL not in df.columns:
    raise SystemExit(
        f"ستون «{NEIGHBORHOOD_COL}» تو دیتاست نیست. اول get_neighborhoods.py رو اجرا کن."
    )

df[NEIGHBORHOOD_COL] = df[NEIGHBORHOOD_COL].fillna("نامشخص")
neighborhood_counts = df[NEIGHBORHOOD_COL].value_counts()
rare_neighborhoods   = neighborhood_counts[neighborhood_counts < MIN_NEIGHBORHOOD_COUNT].index
df[NEIGHBORHOOD_COL] = df[NEIGHBORHOOD_COL].where(
    ~df[NEIGHBORHOOD_COL].isin(rare_neighborhoods), OTHER_NEIGHBORHOOD_LABEL
)

print(f"محله‌های یکتا (بعد از ادغام موارد کم‌تکرار به «{OTHER_NEIGHBORHOOD_LABEL}»): "
      f"{df[NEIGHBORHOOD_COL].nunique()}  ({len(rare_neighborhoods)} محله‌ی کم‌تکرار ادغام شد)")


# برای جلوگیری از نشتی داده، میانگین فقط از train_df ساخته می‌شه
def add_target_encoding(train_df, apply_df, cat_col, target_col, smoothing=TARGET_ENC_SMOOTH,
                         new_col=ENCODED_NEIGHBORHOOD_COL):
    global_mean = train_df[target_col].mean()
    stats = train_df.groupby(cat_col)[target_col].agg(["mean", "count"])
    smoothed = (stats["count"] * stats["mean"] + smoothing * global_mean) / (stats["count"] + smoothing)

    result = apply_df.copy()
    result[new_col] = result[cat_col].map(smoothed).fillna(global_mean)
    return result, smoothed, global_mean


RAW_NUMERIC_FEATURES_FULL = RAW_NUMERIC_FEATURES + ["نسبت اتاق به متراژ"]
FINAL_FEATURES = RAW_NUMERIC_FEATURES_FULL + [ENCODED_NEIGHBORHOOD_COL]

y = df["قیمت کل (عدد)"].copy()

df_train, df_test, y_train, y_test = train_test_split(
    df, y, test_size=0.20, random_state=RANDOM_STATE
)
df_train = df_train.reset_index(drop=True)
df_test  = df_test.reset_index(drop=True)
y_train  = y_train.reset_index(drop=True)
y_test   = y_test.reset_index(drop=True)
df_train["قیمت کل (عدد)"] = y_train.values

df_test_enc, train_encoding_map, train_global_mean = add_target_encoding(
    df_train, df_test, NEIGHBORHOOD_COL, "قیمت کل (عدد)"
)
df_train_enc, _, _ = add_target_encoding(
    df_train, df_train, NEIGHBORHOOD_COL, "قیمت کل (عدد)"
)

X_train = df_train_enc[FINAL_FEATURES].reset_index(drop=True)
X_test  = df_test_enc[FINAL_FEATURES].reset_index(drop=True)

y_train_log = np.log1p(y_train)
print("مدل روی لگاریتم قیمت (log1p) آموزش می‌بینه؛ خطاها/پیش‌بینی‌ها در گزارش به تومان واقعی برگردونده شده‌ن.")
print(f"داده‌های آموزش : {len(X_train)}")
print(f"داده‌های تست   : {len(X_test)}")
print(f"تعداد فیچرهای مدل: {len(FINAL_FEATURES)} "
      f"({len(RAW_NUMERIC_FEATURES_FULL)} عددی + ۱ محله (target-encoded، به‌جای one-hot))")


def build_model(model_type, params):
    if model_type == "rf":
        return RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=-1, **params)
    elif model_type == "xgb":
        return XGBRegressor(random_state=RANDOM_STATE, n_jobs=-1, verbosity=0, **params)
    elif model_type == "catboost":
        return CatBoostRegressor(random_seed=RANDOM_STATE, verbose=0, **params)
    elif model_type == "ridge":
        return Pipeline([
            ("scaler", StandardScaler()),
            ("ridge", Ridge(random_state=RANDOM_STATE, **params)),
        ])
    raise ValueError(model_type)


def get_stratify_bins(y_values, n_bins=N_STRATIFY_BINS):
    return pd.qcut(y_values, q=n_bins, labels=False, duplicates="drop")


def cross_validate(model_type, params, df_source, n_splits, stratified=True):
    df_source = df_source.reset_index(drop=True)
    y_real = df_source["قیمت کل (عدد)"]

    if stratified:
        bins = get_stratify_bins(y_real)
        kf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
        splits = kf.split(df_source, bins)
    else:
        kf = KFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
        splits = kf.split(df_source)

    r2_scores, mae_scores = [], []

    for tr_idx, val_idx in splits:
        tr_df, val_df = df_source.iloc[tr_idx], df_source.iloc[val_idx]

        val_df_enc, _, _ = add_target_encoding(tr_df, val_df, NEIGHBORHOOD_COL, "قیمت کل (عدد)")
        tr_df_enc, _, _  = add_target_encoding(tr_df, tr_df,  NEIGHBORHOOD_COL, "قیمت کل (عدد)")

        X_tr, X_val = tr_df_enc[FINAL_FEATURES], val_df_enc[FINAL_FEATURES]
        y_tr_log  = np.log1p(tr_df["قیمت کل (عدد)"])
        y_val_real = val_df["قیمت کل (عدد)"]

        model = build_model(model_type, params)
        model.fit(X_tr, y_tr_log)
        pred_real = np.expm1(model.predict(X_val))

        r2_scores.append(r2_score(y_val_real, pred_real))
        mae_scores.append(mean_absolute_error(y_val_real, pred_real))

    return np.array(r2_scores), np.array(mae_scores)


PARAM_SPACES = {
    "rf": {
        "n_estimators":      [200, 300, 400, 500, 600, 800, 1000],
        "max_depth":         [6, 8, 10, 12, 14, 16, 20, None],
        "min_samples_leaf":  [1, 2, 3, 4, 6, 8],
        "min_samples_split": [2, 4, 6],
        "max_features":      ["sqrt", "log2", 0.7, 1.0],
    },
    "xgb": {
        "n_estimators":     [300, 500, 700, 900],
        "max_depth":        [3, 4, 5, 6, 7],
        "learning_rate":    [0.01, 0.02, 0.03, 0.05, 0.08],
        "subsample":        [0.7, 0.8, 0.9, 1.0],
        "colsample_bytree": [0.6, 0.7, 0.8, 0.9, 1.0],
        "min_child_weight": [1, 3, 5],
    },
    "catboost": {
        "iterations":    [500, 800, 1200, 1500],
        "depth":         [6, 8, 10],
        "learning_rate": [0.01, 0.02, 0.05, 0.08],
        "l2_leaf_reg":   [1, 3, 5, 7],
    },
    "ridge": {
        "alpha": [0.01, 0.1, 1, 5, 10, 50, 100, 500],
    },
}

PARAM_RANGES_OPTUNA = {
    "rf": {
        "n_estimators":      ("int",   200, 1000),
        "max_depth":         ("int",   5,   25),
        "min_samples_leaf":  ("int",   1,   8),
        "min_samples_split": ("int",   2,   6),
        "max_features":      ("categorical", ["sqrt", "log2", 0.5, 0.7, 0.9, 1.0]),
    },
    "xgb": {
        "n_estimators":     ("int",       200,   1000),
        "max_depth":        ("int",       3,     8),
        "learning_rate":    ("float_log", 0.005, 0.1),
        "subsample":        ("float",     0.6,   1.0),
        "colsample_bytree": ("float",     0.5,   1.0),
        "min_child_weight": ("int",       1,     6),
    },
    "catboost": {
        "iterations":    ("int",       400,   1600),
        "depth":         ("int",       4,     10),
        "learning_rate": ("float_log", 0.005, 0.1),
        "l2_leaf_reg":   ("int",       1,     8),
    },
    "ridge": {
        "alpha": ("float_log", 0.01, 500),
    },
}


def sample_params(space):
    return {k: random.choice(v) for k, v in space.items()}


def random_search(model_type, df_source, n_iter=N_SEARCH_ITER):
    space = PARAM_SPACES[model_type]
    tried = set()
    best = {"params": None, "cv_mae": float("inf")}
    for i in range(n_iter):
        params = sample_params(space)
        key = tuple(sorted(params.items(), key=lambda x: x[0]))
        if key in tried:
            continue
        tried.add(key)
        cv_r2, cv_mae = cross_validate(model_type, params, df_source, n_splits=N_SEARCH_FOLDS)
        print(f"    [{i+1}/{n_iter}] {params} -> CV MAE: {cv_mae.mean():,.0f}")
        if cv_mae.mean() < best["cv_mae"]:
            best = {"params": params, "cv_mae": cv_mae.mean()}
    return best["params"]


def optuna_search(model_type, df_source, n_trials=N_SEARCH_ITER):
    ranges = PARAM_RANGES_OPTUNA[model_type]

    def suggest(trial, name, spec):
        kind = spec[0]
        if kind == "int":
            _, lo, hi = spec
            return trial.suggest_int(name, lo, hi)
        if kind == "float":
            _, lo, hi = spec
            return trial.suggest_float(name, lo, hi)
        if kind == "float_log":
            _, lo, hi = spec
            return trial.suggest_float(name, lo, hi, log=True)
        if kind == "categorical":
            _, choices = spec
            return trial.suggest_categorical(name, choices)
        raise ValueError(f"نوع فضای جستجوی ناشناخته: {kind}")

    def objective(trial):
        params = {k: suggest(trial, k, v) for k, v in ranges.items()}
        _, cv_mae = cross_validate(model_type, params, df_source, n_splits=N_SEARCH_FOLDS)
        return cv_mae.mean()

    sampler = optuna.samplers.TPESampler(seed=RANDOM_STATE)
    study = optuna.create_study(direction="minimize", sampler=sampler)
    study.optimize(objective, n_trials=n_trials,
                    callbacks=[lambda st, tr: print(
                        f"    [{tr.number+1}/{n_trials}] {tr.params} -> CV MAE: {tr.value:,.0f}"
                    )])
    return study.best_params


def tune(model_type, df_source, n_iter=N_SEARCH_ITER):
    if HAS_OPTUNA:
        print(f"  جستجوی hyperparameter بیزی با optuna ({n_iter} trial، {N_SEARCH_FOLDS}-fold)...")
        return optuna_search(model_type, df_source, n_iter)
    print(f"  جستجوی hyperparameter با random search ({n_iter} ترکیب، {N_SEARCH_FOLDS}-fold)...")
    return random_search(model_type, df_source, n_iter)


results = []
MODEL_TYPES = [("ridge", "Ridge Regression"), ("rf", "Random Forest")]
if HAS_XGB:
    MODEL_TYPES.append(("xgb", "XGBoost"))
if HAS_CAT:
    MODEL_TYPES.append(("catboost", "CatBoost"))

for model_type, display_name in MODEL_TYPES:
    print(f"\n{'-'*40}")
    print(f"آموزش {display_name}...")
    t0 = time.time()

    best_params = tune(model_type, df_train)
    print(f"  بهترین پارامترها: {best_params}")

    print(f"  محاسبه Cross Validation نهایی ({N_CV_FOLDS}-fold، price-stratified)...")
    cv_r2, cv_mae = cross_validate(model_type, best_params, df_train, n_splits=N_CV_FOLDS)

    model = build_model(model_type, best_params)
    model.fit(X_train, y_train_log)
    train_time = time.time() - t0

    pred    = np.expm1(model.predict(X_test))
    mae     = mean_absolute_error(y_test, pred)
    med_ae  = median_absolute_error(y_test, pred)
    r2      = r2_score(y_test, pred)
    err_pct = mae / y.mean() * 100

    print(f"  MAE (تست)      : {mae:,.0f} تومان")
    print(f"  Median AE (تست): {med_ae:,.0f} تومان")
    print(f"  خطای نسبی      : {err_pct:.1f}٪")
    print(f"  R² (تست)       : {r2:.3f}")
    print(f"  CV R² میانگین  : {cv_r2.mean():.3f} (±{cv_r2.std():.3f})")
    print(f"  CV MAE میانگین : {cv_mae.mean():,.0f} تومان")
    print(f"  زمان کل        : {train_time:.1f} ثانیه")

    results.append({
        "مدل": display_name, "model_type": model_type, "params": best_params,
        "MAE": mae, "Median AE": med_ae, "خطای نسبی": err_pct, "R²": r2,
        "CV R²": round(cv_r2.mean(), 3), "CV R² std": round(cv_r2.std(), 3),
        "CV MAE": int(cv_mae.mean()), "زمان (s)": round(train_time, 1),
        "model": model, "pred": pred,
    })


print(f"\n\n{'='*70}")
print("جدول مقایسه مدل‌ها")
print(f"{'='*70}")
print(f"{'مدل':<20} {'MAE':>14} {'Median AE':>14} {'R²':>7} {'CV R²':>10}")
print("-" * 70)
for r in results:
    print(f"{r['مدل']:<20} {r['MAE']:>14,.0f} {r['Median AE']:>14,.0f} "
          f"{r['R²']:>7.3f} {r['CV R²']:>10.3f}")
print("-" * 70)

pd.DataFrame([{
    "مدل": r["مدل"], "MAE": int(r["MAE"]), "Median AE": int(r["Median AE"]),
    "خطای نسبی": round(r["خطای نسبی"], 1), "R²": round(r["R²"], 3), "CV R²": r["CV R²"],
    "CV MAE": r["CV MAE"], "زمان (s)": r["زمان (s)"], "پارامترها": str(r["params"]),
} for r in results]).to_csv("model_comparison.csv", index=False, encoding="utf-8-sig")
print("جدول در model_comparison.csv ذخیره شد.")

best = min(results, key=lambda r: r["CV MAE"])
print(f"\nبهترین مدل (بر اساس CV MAE): {best['مدل']}")


try:
    fig, axes = plt.subplots(1, 3, figsize=(20, 6))
    names  = [r["مدل"] for r in results]
    colors = ["#1565C0" if r["مدل"] == best["مدل"] else "#90caf9" for r in results]

    maes = [r["MAE"]/1e9 for r in results]
    bars = axes[0].bar(names, maes, color=colors, edgecolor="white")
    axes[0].set_title("مقایسه MAE تست (میلیارد تومان)")
    axes[0].tick_params(axis="x", rotation=25)
    for bar, val in zip(bars, maes):
        axes[0].text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.01, f"{val:.2f}", ha="center")
    axes[0].grid(axis="y", alpha=0.3)

    cv_r2s = [r["CV R²"] for r in results]
    bars2 = axes[1].bar(names, cv_r2s, color=colors, edgecolor="white")
    axes[1].set_title(f"مقایسه CV R²")
    axes[1].set_ylim(0, 1)
    axes[1].tick_params(axis="x", rotation=25)
    for bar, val in zip(bars2, cv_r2s):
        axes[1].text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.005, f"{val:.3f}", ha="center")
    axes[1].grid(axis="y", alpha=0.3)

    y_b, p_b = y_test.values/1e9, best["pred"]/1e9
    axes[2].scatter(y_b, p_b, alpha=0.4, color="#1565C0", s=20)
    mn, mx = min(y_b.min(), p_b.min()), max(y_b.max(), p_b.max())
    axes[2].plot([mn, mx], [mn, mx], "r--", linewidth=2, label="ایده‌آل")
    axes[2].set_xlabel("قیمت واقعی (میلیارد)")
    axes[2].set_ylabel("قیمت پیش‌بینی (میلیارد)")
    axes[2].set_title(f"Actual vs Predicted - {best['مدل']}\nR²={best['R²']:.3f}")
    axes[2].legend(); axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("model_evaluation.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("نمودار ذخیره شد: model_evaluation.png")
except Exception as e:
    print(f"نمودار: {e}")


print(f"\nآموزش نهایی {best['مدل']} روی کل داده برای دیپلوی...")

df_full = df.copy()
df_full["قیمت کل (عدد)"] = y.values
df_full_enc, full_encoding_map, full_global_mean = add_target_encoding(
    df_full, df_full, NEIGHBORHOOD_COL, "قیمت کل (عدد)"
)
X_full = df_full_enc[FINAL_FEATURES]

final_model = build_model(best["model_type"], best["params"])
final_model.fit(X_full, np.log1p(y))
feature_importance_source = final_model


try:
    if best["model_type"] == "catboost":
        feature_imp = feature_importance_source.get_feature_importance()
    elif best["model_type"] == "ridge":
        feature_imp = np.abs(feature_importance_source.named_steps["ridge"].coef_)
    else:
        feature_imp = feature_importance_source.feature_importances_

    importance = pd.DataFrame({
        "Feature": FINAL_FEATURES, "Importance": feature_imp
    }).sort_values("Importance", ascending=False)

    print("\nویژگی‌های مهم:")
    print(importance.to_string(index=False))
    importance.to_csv("feature_importance.csv", index=False, encoding="utf-8-sig")
except Exception as e:
    print(f"اهمیت ویژگی‌ها: {e}")


artifact = {
    "model": final_model,
    "model_type": best["model_type"],
    "model_name": best["مدل"],
    "params": best["params"],
    "features": FINAL_FEATURES,
    "raw_numeric_features": RAW_NUMERIC_FEATURES,
    "target_transform": "log1p",
    "uses_neighborhood": True,
    "neighborhood_column": NEIGHBORHOOD_COL,
    "neighborhood_encoding_type": "target_encoding",
    "encoded_neighborhood_col": ENCODED_NEIGHBORHOOD_COL,
    "neighborhood_target_encoding": full_encoding_map.to_dict(),
    "neighborhood_global_mean": float(full_global_mean),
    "neighborhood_categories": sorted(df[NEIGHBORHOOD_COL].unique().tolist()),
    "neighborhood_min_count": MIN_NEIGHBORHOOD_COUNT,
    "neighborhood_other_label": OTHER_NEIGHBORHOOD_LABEL,
    "model_min_price": MODEL_MIN_PRICE,
    "model_max_price": MODEL_MAX_PRICE,
    "trained_at": pd.Timestamp.now().isoformat(),
    "n_samples": len(df),
    "metrics": {
        "mae_test": float(best["MAE"]),
        "median_ae_test": float(best["Median AE"]),
        "r2_test": float(best["R²"]),
        "cv_r2_mean": float(best["CV R²"]),
        "cv_mae_mean": float(best["CV MAE"]),
        "err_pct": float(best["خطای نسبی"]),
    },
}

joblib.dump(artifact, "house_price_model.pkl")
print("مدل + متادیتا ذخیره شد: house_price_model.pkl")

print("\n" + "=" * 45)
print("وضعیت نهایی")
print("=" * 45)
print(f"تعداد نمونه‌ها  : {len(df)}")
print(f"محدوده قیمتی   : {MODEL_MIN_PRICE:,} تا {MODEL_MAX_PRICE:,} تومان")
print(f"بهترین مدل     : {best['مدل']}")
print(f"R² (تست)       : {best['R²']:.3f}")
print(f"CV R²          : {best['CV R²']:.3f}")
print(f"MAE (تست)      : {best['MAE']:,.0f} تومان")
print(f"Median AE (تست): {best['Median AE']:,.0f} تومان")
print(f"خطای نسبی      : {best['خطای نسبی']:.1f}٪")
print("=" * 45)
