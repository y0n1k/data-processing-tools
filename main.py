import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, MinMaxScaler
from sklearn.impute import SimpleImputer

# ===================== НАЛАШТУВАННЯ ПІД ВАРІАНТ 9 =====================
VARIANT = 9
INPUT_FILE = f"variant{VARIANT:02d}.csv"
TARGET = "late"
NUM_COLS = ["distance", "time_min", "weight"]
CAT_COLS = ["city", "courier"]
SCALER = "minmax"  # Для варіанту 9 використовується MinMaxScaler
TEST_SIZE = 0.2
RANDOM_STATE = 42
STRATIFY = True  # Класифікація (запізнився чи ні)


# =====================================================================

def build_preprocessor(num_cols, cat_cols, scaler_name: str):
    scaler = StandardScaler() if scaler_name == "standard" else MinMaxScaler()

    num_pipe = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),  # [cite: 37]
        ("scaler", scaler),  # [cite: 39]
    ])

    cat_pipe = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),  # [cite: 37]
        ("onehot", OneHotEncoder(handle_unknown="ignore")),  # [cite: 38]
    ])

    pre = ColumnTransformer(
        transformers=[
            ("num", num_pipe, num_cols),
            ("cat", cat_pipe, cat_cols),
        ],
        remainder="drop"
    )
    return pre


def get_feature_names(pre: ColumnTransformer, num_cols, cat_cols):
    names = []
    names.extend(num_cols)
    ohe = pre.named_transformers_["cat"].named_steps["onehot"]
    cat_names = list(ohe.get_feature_names_out(cat_cols))
    names.extend(cat_names)
    return names


def main():
    # Завантаження даних
    if not Path(INPUT_FILE).exists():
        print(f"Помилка: Файл {INPUT_FILE} не знайдено!")
        return

    df = pd.read_csv(INPUT_FILE)

    # 1) Формування X та y
    X = df[NUM_COLS + CAT_COLS].copy()
    y = df[TARGET].copy()

    # 2) Розподіл на навчальну та тестову вибірки
    strat = y if STRATIFY else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=strat
    )  # [cite: 41, 147, 148]

    # 3) Препроцесинг (fit тільки на train!)
    pre = build_preprocessor(NUM_COLS, CAT_COLS, SCALER)
    X_train_t = pre.fit_transform(X_train)  # [cite: 21, 152]
    X_test_t = pre.transform(X_test)  # [cite: 21, 153]

    # 4) Конвертація в dense формат для збереження
    def to_dense(a):
        return a.toarray() if hasattr(a, "toarray") else np.asarray(a)

    X_train_dense = to_dense(X_train_t)
    X_test_dense = to_dense(X_test_t)
    feature_names = get_feature_names(pre, NUM_COLS, CAT_COLS)

    # 5) Збереження результатів
    np.save(f"X_train_variant{VARIANT:02d}.npy", X_train_dense)
    np.save(f"X_test_variant{VARIANT:02d}.npy", X_test_dense)
    np.save(f"y_train_variant{VARIANT:02d}.npy", np.asarray(y_train))
    np.save(f"y_test_variant{VARIANT:02d}.npy", np.asarray(y_test))

    # 6) Збереження обробленого CSV
    X_all = np.vstack([X_train_dense, X_test_dense])
    y_all = np.concatenate([np.asarray(y_train), np.asarray(y_test)])
    df_features = pd.DataFrame(X_all, columns=feature_names)
    df_features[TARGET] = y_all
    df_features.to_csv(f"features_variant{VARIANT:02d}.csv", index=False)

    # 7) Генерація звіту
    lines = [
        f"Лабораторна робота №5 — Звіт (Варіант {VARIANT})",
        f"Вхідний файл: {INPUT_FILE}",
        f"TARGET: {TARGET}",
        f"NUM_COLS: {NUM_COLS}",
        f"CAT_COLS: {CAT_COLS}",
        f"Scaler: {SCALER}",
        "",
        f"Train size: {len(X_train)} | Test size: {len(X_test)}",
        f"X_train transformed shape: {X_train_dense.shape}",
        f"X_test transformed shape: {X_test_dense.shape}",
        "",
        "Назви ознак після One-Hot Encoding:",
        ", ".join(feature_names)
    ]
    Path(f"report_variant{VARIANT:02d}.txt").write_text("\n".join(lines), encoding="utf-8")
    print(f"Файли для Варіанту {VARIANT} успішно збережено!")


if __name__ == "__main__":
    main()