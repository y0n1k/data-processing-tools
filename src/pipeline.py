import json

import platform

from datetime import datetime

from pathlib import Path

import joblib

import numpy as np

from sklearn.model_selection import train_test_split

from sklearn.pipeline import Pipeline

from .config import Config

from .logger import setup_logger

from .io import ensure_dirs, load_csv, save_csv

from .preprocess import build_preprocessor

from .train import build_model

from .evaluate import evaluate


def run_pipeline(config_path: str):
    cfg = Config.load(config_path)

    seed = int(cfg.get("project", "seed", default=42))

    np.random.seed(seed)

    run_id_mode = cfg.get("project", "run_id_mode", default="timestamp")

    run_id = cfg.get("project", "run_id", default="run_local")

    if run_id_mode == "timestamp":
        run_id = datetime.now().strftime("%Y%m%d_%H%M%S")

    artifacts_dir = cfg.get("output", "artifacts_dir", default="artifacts")

    logs_dir = cfg.get("output", "logs_dir", default="logs")

    run_dir = Path(artifacts_dir) / f"run_{run_id}"

    ensure_dirs(str(run_dir / "models"), str(run_dir / "predictions"),

                str(run_dir / "metrics"), str(run_dir / "reports"), logs_dir)

    logger, log_file = setup_logger(logs_dir, run_id)

    logger.info(f"Run ID: {run_id}")

    logger.info(f"Python: {platform.python_version()} | Platform: {platform.platform()}")

    logger.info(f"Config: {config_path} | Log: {log_file}")

    input_csv = cfg.get("data", "input_csv")

    target = cfg.get("data", "target")

    num_cols = cfg.get("data", "num_cols", default=[])

    cat_cols = cfg.get("data", "cat_cols", default=[])

    test_size = float(cfg.get("data", "test_size", default=0.2))

    task = cfg.get("model", "task")

    model_name = cfg.get("model", "name")

    params = cfg.get("model", "params", default={})

    params["seed"] = seed

    # Load

    df = load_csv(input_csv)

    logger.info(f"Loaded data: {df.shape} from {input_csv}")

    df = df.drop_duplicates().copy()

    # Validate columns

    needed = set([target] + num_cols + cat_cols)

    missing = [c for c in needed if c not in df.columns]

    if missing:
        raise ValueError(f"Missing columns in CSV: {missing}")

    X = df[num_cols + cat_cols].copy()

    y = df[target].copy()

    strat = y if task == "classification" and y.nunique() > 1 else None

    X_train, X_test, y_train, y_test = train_test_split(

        X, y, test_size=test_size, random_state=seed, stratify=strat

    )

    pre = build_preprocessor(num_cols, cat_cols)

    model = build_model(task, model_name, params)

    pipe = Pipeline([

        ("preprocess", pre),

        ("model", model),

    ])

    # Train

    pipe.fit(X_train, y_train)

    logger.info("Model trained.")

    # Predict

    y_pred = pipe.predict(X_test)

    y_proba = None

    if task == "classification" and hasattr(pipe.named_steps["model"], "predict_proba"):
        y_proba = pipe.predict_proba(X_test)[:, 1]

    metrics = evaluate(task, y_test, y_pred, y_proba)

    logger.info(f"Metrics: {metrics}")

    # Save model

    model_path = run_dir / "models" / "model.joblib"

    joblib.dump(pipe, model_path)

    # Save metrics

    metrics_path = run_dir / "metrics" / "metrics.json"

    metrics_path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")

    # Save predictions

    pred_df = X_test.copy()

    pred_df["y_true"] = y_test.values

    pred_df["y_pred"] = y_pred

    if y_proba is not None:
        pred_df["y_proba"] = y_proba

    save_csv(pred_df, str(run_dir / "predictions" / "predictions.csv"))

    # Save report

    report = []

    report.append(f"# Report: run_{run_id}")

    report.append(f"- Input: {input_csv}")

    report.append(f"- Task: {task}")

    report.append(f"- Target: {target}")

    report.append(f"- Num cols: {num_cols}")

    report.append(f"- Cat cols: {cat_cols}")

    report.append(f"- Model: {model_name}")

    report.append(f"- Metrics: {metrics}")

    # ваіант9
    if task == "classification":
        roc_auc_val = metrics.get("roc_auc")
        if roc_auc_val is not None:
            report.append(f"- [Variant 9] ROC-AUC is available: {roc_auc_val:.4f}")
            logger.info(f"Variant 9 Check: ROC-AUC is available ({roc_auc_val:.4f})")
        else:
            warning_msg = "WARNING: ROC-AUC score is NOT available (e.g., model lacks predict_proba)."
            report.append(f"- [Variant 9] {warning_msg}")
            logger.warning(f"Variant 9 Check: {warning_msg}")

    report.append("")

    report.append("## Notes (fill by student)")

    report.append("- Data quality, assumptions, and next steps.")

    (run_dir / "reports" / "report.md").write_text("\n".join(report), encoding="utf-8")

    # Save config snapshot

    (run_dir / "reports" / "config_snapshot.yaml").write_text(

        Path(config_path).read_text(encoding="utf-8"), encoding="utf-8"

    )

    logger.info(f"Artifacts saved to: {run_dir}")
