import pandas as pd
import numpy as np
from pathlib import Path

# ===================== ПАРАМЕТРИ ВАРІАНТУ =====================
VARIANT = 9
INPUT_FILE = "variant09.csv"

# Ключі для пошуку дублікатів
DUP_KEYS = ["delivery_id"]

# Який запис залишати при дублікати за ключами
KEEP = "last"

# Колонки по типах
NUM_COLS = ["time_min", "distance_km"]
CAT_COLS = ["city", "courier"]

# Outlier колонка та метод
OUTLIER_COL = "time_min"
OUTLIER_METHOD = "iqr"

# Дія з аномаліями для варіанту 9: mark + drop
OUTLIER_ACTION = "drop"

# Для clip: межі або None
CLIP_MIN = None
CLIP_MAX = None

# ===================== ДОПОМІЖНІ ФУНКЦІЇ =====================
def missing_summary(df: pd.DataFrame) -> pd.DataFrame:
    total = len(df)
    miss = df.isna().sum()
    pct = (miss / max(total, 1) * 100).round(2)
    return pd.DataFrame({"missing": miss, "missing_%": pct}).sort_values("missing", ascending=False)

def iqr_bounds(series: pd.Series):
    q1 = series.quantile(0.25)
    q3 = series.quantile(0.75)
    iqr = q3 - q1
    lo = q1 - 1.5 * iqr
    hi = q3 + 1.5 * iqr
    return lo, hi

def zscore_mask(series: pd.Series, threshold=3.0):
    s = series.astype(float)
    mu = s.mean()
    sd = s.std()
    z = (s - mu) / (sd + 1e-12)
    return z.abs() > threshold

def coerce_types(df: pd.DataFrame, num_cols, cat_cols):
    for c in num_cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    for c in cat_cols:
        if c in df.columns:
            df[c] = df[c].astype("string")
    return df

# ===================== ОБРОБКА ПРОПУСКІВ =====================
def fill_missing(df: pd.DataFrame, num_cols, cat_cols):
    # числові → медіана
    for c in num_cols:
        if c in df.columns:
            med = df[c].median()
            df[c] = df[c].fillna(med)

    # категоріальні → мода або Unknown
    for c in cat_cols:
        if c in df.columns:
            if c == "courier":
                fill = "Unknown"
            else:
                mode = df[c].mode(dropna=True)
                fill = mode.iloc[0] if len(mode) else "Unknown"
            df[c] = df[c].fillna(fill).replace("", fill)
    return df

# ===================== OUTLIERS =====================
def detect_outliers(df: pd.DataFrame, col: str, method: str):
    s = df[col]
    mask = pd.Series(False, index=df.index)
    lo = hi = None

    if col not in df.columns:
        return mask, lo, hi

    if method == "iqr":
        ss = s.dropna()
        lo, hi = iqr_bounds(ss)
        mask = (s < lo) | (s > hi)

    elif method == "zscore":
        mask = zscore_mask(s, threshold=3.0)

    else:
        raise ValueError("method must be 'iqr' or 'zscore'")

    mask = mask.fillna(False)
    return mask, lo, hi

def apply_outlier_action(df: pd.DataFrame, col: str, mask: pd.Series, action: str, lo=None, hi=None):
    flag_col = f"is_outlier_{col}"
    df[flag_col] = mask.astype(int)

    outliers_df = df[df[flag_col] == 1].copy()

    if action == "mark_only":
        return df, outliers_df

    if action == "drop":
        df2 = df[df[flag_col] == 0].copy()
        return df2, outliers_df

    if action == "clip":
        clip_lo = lo if lo is not None else df[col].quantile(0.01)
        clip_hi = hi if hi is not None else df[col].quantile(0.99)
        df[col] = df[col].clip(lower=clip_lo, upper=clip_hi)
        return df, outliers_df

    raise ValueError("action must be mark_only/drop/clip")

# ===================== MAIN =====================
def main():
    df = pd.read_csv(INPUT_FILE)

    rows_before = len(df)

    # 0) типи
    df = coerce_types(df, NUM_COLS, CAT_COLS)

    # 1) звіт ДО
    miss_before = missing_summary(df)
    dup_full_before = int(df.duplicated().sum())
    dup_key_before = int(df.duplicated(subset=DUP_KEYS).sum()) if all(k in df.columns for k in DUP_KEYS) else 0

    # 2) пропуски
    df = fill_missing(df, NUM_COLS, CAT_COLS)

    # 3) дублікати
    df = df.drop_duplicates()
    if all(k in df.columns for k in DUP_KEYS):
        df = df.drop_duplicates(subset=DUP_KEYS, keep=KEEP)

    rows_after_dedup = len(df)

    # 4) outliers
    out_mask, lo, hi = detect_outliers(df, OUTLIER_COL, OUTLIER_METHOD)
    df_clean, df_outliers = apply_outlier_action(df, OUTLIER_COL, out_mask, OUTLIER_ACTION, lo, hi)

    # 5) звіт ПІСЛЯ
    miss_after = missing_summary(df_clean)
    dup_full_after = int(df_clean.duplicated().sum())
    dup_key_after = int(df_clean.duplicated(subset=DUP_KEYS).sum()) if all(k in df_clean.columns for k in DUP_KEYS) else 0
    out_cnt = int(df_outliers.shape[0])

    # 6) збереження
    out_clean = f"clean_variant{VARIANT:02d}.csv"
    out_outl = f"outliers_variant{VARIANT:02d}.csv"
    out_rep = f"report_variant{VARIANT:02d}.txt"

    df_clean.to_csv(out_clean, index=False)
    df_outliers.to_csv(out_outl, index=False)

    # 7) report
    lines = []
    lines.append(f"Лабораторна робота №4 — Звіт (Варіант {VARIANT})")
    lines.append(f"Вхідний файл: {INPUT_FILE}")
    lines.append("")
    lines.append("== ДО очищення ==")
    lines.append(f"Рядків: {rows_before}")
    lines.append(f"Повних дублікатів: {dup_full_before}")
    lines.append(f"Дублікатів за ключем {DUP_KEYS}: {dup_key_before}")
    lines.append("Пропуски по колонках:")
    lines.append(miss_before.to_string())
    lines.append("")
    lines.append("== Налаштування очищення ==")
    lines.append(f"Числові колонки: {NUM_COLS}")
    lines.append(f"Категоріальні колонки: {CAT_COLS}")
    lines.append("Пропуски: courier -> 'Unknown', time_min -> медіана")
    lines.append(f"Outlier column: {OUTLIER_COL}")
    lines.append(f"Outlier method: {OUTLIER_METHOD}")
    lines.append(f"Outlier action: {OUTLIER_ACTION}")
    lines.append("")
    lines.append("== ПІСЛЯ очищення ==")
    lines.append(f"Рядків після видалення дублікатів: {rows_after_dedup}")
    lines.append(f"Рядків після видалення аномалій: {len(df_clean)}")
    lines.append(f"Повних дублікатів: {dup_full_after}")
    lines.append(f"Дублікатів за ключем {DUP_KEYS}: {dup_key_after}")
    lines.append(f"Аномалій у '{OUTLIER_COL}' (виявлено): {out_cnt}")
    if lo is not None and hi is not None:
        lines.append(f"Outlier bounds (IQR): {lo:.4f} .. {hi:.4f}")
    lines.append("Пропуски по колонках:")
    lines.append(miss_after.to_string())
    lines.append("")
    lines.append("Файли результатів:")
    lines.append(f"- {out_clean}")
    lines.append(f"- {out_outl}")
    lines.append(f"- {out_rep}")

    Path(out_rep).write_text("\n".join(lines), encoding="utf-8")

    print("Saved ✅:", out_clean, out_outl, out_rep)

if __name__ == "__main__":
    main()
