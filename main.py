import pandas as pd
from pathlib import Path

# ===================== НАЛАШТУВАННЯ ПІД ВАРІАНТ =====================
VARIANT = 9

FILE_A = "A.csv"
FILE_B = "B.csv"

# Ключ злиття
MERGE_KEY = "subject_id"
MERGE_HOW = "left"

# Фільтр для варіанту 9: score < 60
def apply_filter(df: pd.DataFrame) -> pd.DataFrame:
    return df[df["score"] < 60]

# Групування для варіанту 9
GROUP_COL = "subject_id"
AGG_COL = "score"

def group_report(df: pd.DataFrame) -> pd.DataFrame:
    return (
        df.groupby(GROUP_COL)[AGG_COL]
          .agg(count="count", mean="mean", min="min")
          .sort_values("mean", ascending=False)
          .reset_index()
    )

# ===================== ЗВІТ =====================
def make_text_report(dfA, dfB, dfF, grp, merged) -> str:
    lines = []
    lines.append(f"Лабораторна робота №3 — Звіт (Варіант {VARIANT})")
    lines.append("")
    lines.append("== Таблиця A ==")
    lines.append(f"shape: {dfA.shape}")
    lines.append(f"columns: {list(dfA.columns)}")
    lines.append(f"dtypes:\n{dfA.dtypes}")
    lines.append("head(5):")
    lines.append(dfA.head(5).to_string(index=False))
    lines.append("")
    lines.append("== Таблиця B ==")
    lines.append(f"shape: {dfB.shape}")
    lines.append(f"columns: {list(dfB.columns)}")
    lines.append(f"dtypes:\n{dfB.dtypes}")
    lines.append("head(5):")
    lines.append(dfB.head(5).to_string(index=False))
    lines.append("")
    lines.append("== Після фільтрації A ==")
    lines.append(f"shape: {dfF.shape}")
    lines.append("head(5):")
    lines.append(dfF.head(5).to_string(index=False))
    lines.append("")
    lines.append("== GroupBy report (перші 10 рядків) ==")
    lines.append(grp.head(10).to_string(index=False))
    lines.append("")
    lines.append("== Merge result ==")
    lines.append(f"merge key: {MERGE_KEY}, how: {MERGE_HOW}")
    lines.append(f"shape: {merged.shape}")
    lines.append("head(5):")
    lines.append(merged.head(5).to_string(index=False))
    lines.append("")
    return "\n".join(lines)

# ===================== MAIN =====================
def main():
    # 1) читання
    dfA = pd.read_csv(FILE_A)
    dfB = pd.read_csv(FILE_B)

    print("A:", dfA.shape, "B:", dfB.shape)
    print("A columns:", list(dfA.columns))
    print("B columns:", list(dfB.columns))
    print("A dtypes:")
    print(dfA.dtypes)
    print("B dtypes:")
    print(dfB.dtypes)
    print("A head(5):")
    print(dfA.head(5))
    print("B head(5):")
    print(dfB.head(5))

    # 2) фільтрація
    dfF = apply_filter(dfA)

    # 3) groupby + agg
    grp = group_report(dfF)

    # 4) merge
    merged = pd.merge(dfF, dfB, on=MERGE_KEY, how=MERGE_HOW)

    # 5) збереження
    dfF.to_csv(f"filtered_variant{VARIANT:02d}.csv", index=False)
    grp.to_csv(f"group_report_variant{VARIANT:02d}.csv", index=False)
    merged.to_csv(f"merged_variant{VARIANT:02d}.csv", index=False)

    report = make_text_report(dfA, dfB, dfF, grp, merged)
    Path(f"report_variant{VARIANT:02d}.txt").write_text(report, encoding="utf-8")

    print("Saved ✅: filtered, group_report, merged, report")

if __name__ == "__main__":
    main()
