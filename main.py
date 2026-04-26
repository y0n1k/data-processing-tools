import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# ===================== НАЛАШТУВАННЯ ПІД ВАРІАНТ 9 =====================
VARIANT = 9
INPUT_FILE = f"variant{VARIANT:02d}.csv"

# Вкажіть колонки під датасет "Доставка":
NUM_HIST = "time_min"  # гістограма
X_SCAT = "distance"  # scatter X
Y_SCAT = "time_min"  # scatter Y
CAT_GROUP = "courier"  # категорія для box/violin
NUM_GROUP = "time_min"  # числова для box/violin

# Для Bar chart (частка late по city)
BAR_CAT = "city"
BAR_VAL = "late"

# Для тренду (дати немає у 9 варіанті)
DATE_COL = None
TREND_VALUE = None
TREND_FREQ = "D"


# ===================== ДОПОМІЖНІ =====================
def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)


def save_fig(path: Path, title: str):
    plt.title(title)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def missing_report(df: pd.DataFrame) -> pd.DataFrame:
    miss = df.isna().sum()
    pct = (miss / len(df) * 100).round(2)
    return pd.DataFrame({"missing": miss, "missing_%": pct}).sort_values("missing", ascending=False)


# ===================== MAIN =====================
def main():
    # Завантаження даних
    df = pd.read_csv(INPUT_FILE)
    plots_dir = Path(f"plots_variant{VARIANT:02d}")
    ensure_dir(plots_dir)

    # 1) базовий EDA
    miss = missing_report(df)

    # 2) гістограма
    plt.figure()
    sns.histplot(df[NUM_HIST], kde=True)
    save_fig(plots_dir / "01_hist.png", f"Histogram: {NUM_HIST}")

    # 3) scatter
    plt.figure()
    sns.scatterplot(data=df, x=X_SCAT, y=Y_SCAT)
    save_fig(plots_dir / "02_scatter.png", f"Scatter: {X_SCAT} vs {Y_SCAT}")

    # 4) boxplot
    plt.figure(figsize=(10, 4))
    sns.boxplot(data=df, x=CAT_GROUP, y=NUM_GROUP)
    plt.xticks(rotation=45)
    save_fig(plots_dir / "03_box.png", f"Boxplot: {NUM_GROUP} by {CAT_GROUP}")

    # 5) bar chart (частка late по city)
    plt.figure(figsize=(10, 4))
    # Вираховуємо середнє значення late (частку) для кожного міста
    late_rate = df.groupby(BAR_CAT)[BAR_VAL].mean().sort_values(ascending=False)
    sns.barplot(x=late_rate.index.astype(str), y=late_rate.values)
    plt.xticks(rotation=45)
    plt.ylabel("Late Rate")
    save_fig(plots_dir / "04_bar_late_rate.png", f"Late rate by {BAR_CAT}")

    # 6) trend (пропускаємо, бо DATE_COL = None)
    trend_done = False

    # 7) heatmap кореляцій (числові)
    num_df = df.select_dtypes(include="number")
    if num_df.shape[1] >= 2:
        corr = num_df.corr(numeric_only=True)
        plt.figure(figsize=(8, 6))
        sns.heatmap(corr, annot=True, cmap="coolwarm")
        save_fig(plots_dir / "06_corr_heatmap.png", "Correlation heatmap")

    # 8) звіт
    lines = []
    lines.append(f"Лабораторна робота №6 — Звіт (Варіант {VARIANT})")
    lines.append(f"Вхідний файл: {INPUT_FILE}")
    lines.append("")
    lines.append(f"Розмір датасету: {df.shape}")
    lines.append("Колонки та типи:")
    lines.append(df.dtypes.to_string())
    lines.append("")
    lines.append("Пропуски (top-10):")
    lines.append(miss.head(10).to_string())
    lines.append("")
    lines.append("Згенеровані графіки:")
    lines.append(f"- 01_hist.png (розподіл {NUM_HIST})")
    lines.append(f"- 02_scatter.png (зв’язок {X_SCAT} vs {Y_SCAT})")
    lines.append(f"- 03_box.png (порівняння {NUM_GROUP} між {CAT_GROUP})")
    lines.append(f"- 04_bar_late_rate.png (частка {BAR_VAL} по {BAR_CAT})")
    lines.append(f"- 06_corr_heatmap.png (кореляції числових)")
    lines.append("")
    lines.append("Інтерпретація (приклад структури):")
    lines.append("1) За гістограмою видно форму розподілу часу доставки.")
    lines.append("2) Scatter показує лінійну залежність між відстанню та часом доставки.")
    lines.append("3) Boxplot демонструє, які кур'єри доставляють швидше або мають більше затримок.")
    lines.append("4) Стовпчаста діаграма показує міста з найбільшою часткою запізнень.")
    lines.append("5) Heatmap допомагає виділити найсильніші кореляції між числовими ознаками.")

    Path(f"report_variant{VARIANT:02d}.txt").write_text("\n".join(lines), encoding="utf-8")
    print("Saved ✅:", plots_dir, f"report_variant{VARIANT:02d}.txt")


if __name__ == "__main__":
    main()