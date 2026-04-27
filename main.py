import pandas as pd
import numpy as np
from pathlib import Path
from scipy import stats

# ===================== НАЛАШТУВАННЯ ПІД ВАРІАНТ 9 =====================
VARIANT = 9
INPUT_FILE = f"variant{VARIANT:02d}.csv"
ALPHA = 0.05

# 2 числові для описової статистики і кореляції
NUM1 = "distance"
NUM2 = "time_min"

# 1 категоріальна для частот
CAT = "late"

# Гіпотеза: тип тесту "ttest" | "mannwhitney" | "anova" | "chi2"
TEST_TYPE = "mannwhitney"

# Для двогрупових тестів:
GROUP_COL = "late"
GROUP_A = "0"
GROUP_B = "1"
VALUE_COL = "time_min"


# ===================== ДОПОМІЖНІ =====================
def descriptive(series: pd.Series) -> dict:
    s = pd.to_numeric(series, errors="coerce").dropna()
    return {
        "n": int(s.shape[0]),
        "mean": float(s.mean()),
        "median": float(s.median()),
        "std": float(s.std(ddof=1)) if s.shape[0] > 1 else float("nan"),
        "min": float(s.min()),
        "max": float(s.max()),
        "q1": float(s.quantile(0.25)),
        "q3": float(s.quantile(0.75)),
    }


def cohens_d(x, y):
    x = np.asarray(x)
    y = np.asarray(y)
    x = x[~np.isnan(x)]
    y = y[~np.isnan(y)]
    nx, ny = len(x), len(y)
    if nx < 2 or ny < 2:
        return np.nan
    sx = np.var(x, ddof=1)
    sy = np.var(y, ddof=1)
    sp = np.sqrt(((nx - 1) * sx + (ny - 1) * sy) / (nx + ny - 2))
    return (np.mean(x) - np.mean(y)) / (sp + 1e-12)


# ===================== MAIN =====================
def main():
    df = pd.read_csv(INPUT_FILE)

    # 1) Базова інформація
    lines = []
    lines.append(f"Лабораторна робота №7 — Звіт (Варіант {VARIANT})")
    lines.append(f"Вхідний файл: {INPUT_FILE}")
    lines.append(f"Рівень значущості α = {ALPHA}")
    lines.append("")
    lines.append(f"Розмір датасету: {df.shape}")
    lines.append("")

    # 2) Описова статистика
    d1 = descriptive(df[NUM1]) if NUM1 in df.columns else None
    d2 = descriptive(df[NUM2]) if NUM2 in df.columns else None

    lines.append("== Описова статистика ==")
    if d1:
        lines.append(f"{NUM1}: {d1}")
    if d2:
        lines.append(f"{NUM2}: {d2}")
    lines.append("")

    # 3) Частоти категоріальної
    lines.append("== Частоти категоріальної змінної ==")
    if CAT in df.columns:
        freq = df[CAT].astype("string").value_counts(dropna=False).head(10)
        lines.append(freq.to_string())
    else:
        lines.append(f"Колонка {CAT} не знайдена.")
    lines.append("")

    # 4) Кореляція (Pearson + Spearman)
    lines.append("== Кореляційний аналіз ==")
    if NUM1 in df.columns and NUM2 in df.columns:
        x = pd.to_numeric(df[NUM1], errors="coerce")
        y = pd.to_numeric(df[NUM2], errors="coerce")
        mask = x.notna() & y.notna()
        x, y = x[mask], y[mask]

        pearson_r, pearson_p = stats.pearsonr(x, y) if len(x) >= 3 else (np.nan, np.nan)
        spearman_r, spearman_p = stats.spearmanr(x, y) if len(x) >= 3 else (np.nan, np.nan)

        lines.append(f"Pearson r = {pearson_r:.4f}, p = {pearson_p:.6f}")
        lines.append(f"Spearman ρ = {spearman_r:.4f}, p = {spearman_p:.6f}")
    else:
        lines.append("Не знайдено NUM1/NUM2 для кореляції.")
    lines.append("")

    # 5) Гіпотеза
    lines.append("== Перевірка статистичної гіпотези ==")
    if TEST_TYPE == "mannwhitney":
        sub = df[[GROUP_COL, VALUE_COL]].copy()
        sub[VALUE_COL] = pd.to_numeric(sub[VALUE_COL], errors="coerce")
        sub = sub.dropna()

        gA = sub[sub[GROUP_COL].astype(str) == str(GROUP_A)][VALUE_COL].to_numpy()
        gB = sub[sub[GROUP_COL].astype(str) == str(GROUP_B)][VALUE_COL].to_numpy()

        # Обчислення статистики та p-value
        u_stat, p_val = stats.mannwhitneyu(gA, gB, alternative="two-sided") if len(gA) > 0 and len(gB) > 0 else (
        np.nan, np.nan)

        # ДОДАНО: Обчислення ефект-розміру (Cohen's d)
        d = cohens_d(gA, gB)

        lines.append(f"Тест: Mann–Whitney U для {VALUE_COL} між групами late={GROUP_A} і late={GROUP_B}")
        # ДОДАНО: Виведення Cohen's d у звіт
        lines.append(f"U = {u_stat:.4f}, p = {p_val:.6f}, Cohen's d = {d:.4f}")
        lines.append("H0: розподіли часу доставки однакові. H1: розподіли часу доставки відрізняються.")
        lines.append("Висновок: " + ("Відхиляємо H0 (є різниця)." if p_val < ALPHA else "Немає підстав відхилити H0."))
    else:
        lines.append("Налаштовано інший тест. Перевірте параметр TEST_TYPE.")

    lines.append("")
    lines.append("== Підсумкові статистичні висновки (приклад) ==")
    lines.append("1) Описова статистика демонструє середні значення та розкид часу доставки і відстаней.")
    lines.append("2) Кореляційний аналіз підтверджує наявність зв'язку між відстанню та часом.")
    lines.append(
        "3) Перевірка гіпотези (U-тест) дає змогу визначити, чи статистично значущо відрізняється час доставки у випадках запізнень.")

    Path(f"report_variant{VARIANT:02d}.txt").write_text("\n".join(lines), encoding="utf-8")
    print("Saved ✅:", f"report_variant{VARIANT:02d}.txt")


if __name__ == "__main__":
    main()