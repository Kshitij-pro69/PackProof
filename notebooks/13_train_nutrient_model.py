import os
from pathlib import Path
import sys
os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
import shap

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.labellens.nutrient_model import build_features, feature_name_at

DATA_DIR = Path("data/processed/nutrients")
MODEL_DIR = Path("models/nutrient")
EVAL_DIR = Path("eval")

TARGETS = [
    ("sugars", "sugars_100g"),
    ("fat", "fat_100g"),
    ("proteins", "proteins_100g"),
    ("energy_kcal", "energy_kcal_100g"),
]

LGB_PARAMS = {
    "objective": "regression",
    "metric": "l1",
    "learning_rate": 0.08,
    "num_leaves": 63,
    "max_bin": 63,
    "min_child_samples": 50,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.15,
    "n_jobs": -1,
    "seed": 42,
    "verbose": -1,
}


def _metrics(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, float]:
    err = np.abs(y_true - y_pred)
    return float(np.mean(err)), float(np.median(err))


def main() -> None:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    EVAL_DIR.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_parquet(DATA_DIR / "train.parquet")
    val_df = pd.read_parquet(DATA_DIR / "val.parquet")
    test_df = pd.read_parquet(DATA_DIR / "test.parquet")

    print(f"Building features (train={len(train_df):,}, val={len(val_df):,}, test={len(test_df):,})...")
    X_train = build_features(train_df)
    X_val = build_features(val_df)
    X_test = build_features(test_df)

    mlflow.set_tracking_uri(Path("mlruns").resolve().as_uri())
    mlflow.set_experiment("nutrient_estimator")

    summary_rows = []
    sugars_booster = None
    sugars_pred = None
    sugars_base = None

    with mlflow.start_run(run_name="lgbm_nutrient_v1"):
        mlflow.log_params(LGB_PARAMS)
        mlflow.log_param("n_train", len(train_df))
        mlflow.log_param("n_val", len(val_df))
        mlflow.log_param("n_test", len(test_df))

        for name, col in TARGETS:
            y_train = train_df[col].to_numpy(dtype=np.float32)
            y_val = val_df[col].to_numpy(dtype=np.float32)
            y_test = test_df[col].to_numpy(dtype=np.float32)

            # Baseline: median per coarse_category from train.
            cat_med = train_df.groupby("coarse_category")[col].median()
            global_med = float(train_df[col].median())
            base_pred = test_df["coarse_category"].map(cat_med).fillna(global_med).to_numpy(dtype=np.float32)
            base_mae, base_medae = _metrics(y_test, base_pred)

            print(f"\nTraining LightGBM for {name}...", flush=True)
            dtrain = lgb.Dataset(X_train, label=y_train, free_raw_data=False)
            dval = lgb.Dataset(X_val, label=y_val, reference=dtrain, free_raw_data=False)
            booster = lgb.train(
                LGB_PARAMS,
                dtrain,
                num_boost_round=600,
                valid_sets=[dval],
                callbacks=[lgb.early_stopping(30, verbose=False), lgb.log_evaluation(100)],
            )

            pred = np.clip(booster.predict(X_test, num_iteration=booster.best_iteration), 0.0, 900.0 if name == "energy_kcal" else 100.0)
            mae, medae = _metrics(y_test, pred)

            model_path = MODEL_DIR / f"{name}.txt"
            booster.save_model(str(model_path))

            mlflow.log_metrics({
                f"{name}_test_mae": mae,
                f"{name}_test_medae": medae,
                f"{name}_baseline_mae": base_mae,
                f"{name}_baseline_medae": base_medae,
                f"{name}_best_iter": booster.best_iteration,
            })

            summary_rows.append({
                "target": name,
                "model_mae": round(mae, 2),
                "base_mae": round(base_mae, 2),
                "model_medae": round(medae, 2),
                "base_medae": round(base_medae, 2),
                "best_iter": booster.best_iteration,
            })

            if name == "sugars":
                sugars_booster = booster
                sugars_pred = pred
                sugars_base = base_pred

    print("\n=== Test MAE & Median AE: LightGBM vs Coarse-Category Median Baseline ===")
    print(pd.DataFrame(summary_rows).to_string(index=False))

    print("\n=== Sugars Test MAE per Coarse Category ===")
    sug_eval = pd.DataFrame({
        "coarse_category": test_df["coarse_category"].to_numpy(),
        "model_ae": np.abs(test_df["sugars_100g"].to_numpy() - sugars_pred),
        "base_ae": np.abs(test_df["sugars_100g"].to_numpy() - sugars_base),
    })
    cat_tbl = (
        sug_eval.groupby("coarse_category")
        .agg(n=("model_ae", "size"), model_mae=("model_ae", "mean"), base_mae=("base_ae", "mean"))
        .sort_values("n", ascending=False)
        .round(2)
    )
    print(cat_tbl.to_string())

    # SHAP on 2,000 test rows using LightGBM's exact TreeSHAP (sparse-native).
    rng = np.random.default_rng(42)
    shap_idx = rng.choice(len(test_df), size=min(2000, len(test_df)), replace=False)
    X_shap = X_test[shap_idx]
    contrib = sugars_booster.predict(X_shap, num_iteration=sugars_booster.best_iteration, pred_contrib=True)
    shap_vals = contrib[:, :-1]
    mean_abs = np.asarray(np.abs(shap_vals).mean(axis=0)).ravel()

    top15_idx = np.argsort(mean_abs)[::-1][:15]
    print("\n=== Top 15 Features for Sugars (mean |SHAP| on 2,000 test rows) ===")
    for rank, fidx in enumerate(top15_idx, start=1):
        print(f"  {rank:>2}. {feature_name_at(int(fidx)):<30} {mean_abs[fidx]:.4f}")

    top20_idx = np.argsort(mean_abs)[::-1][:20]
    top20_names = [feature_name_at(int(i)) for i in top20_idx]
    shap_top20 = shap_vals[:, top20_idx].toarray() if hasattr(shap_vals, "toarray") else np.asarray(shap_vals[:, top20_idx])
    plt.figure(figsize=(9, 6))
    shap.summary_plot(
        shap_top20,
        X_shap[:, top20_idx].toarray(),
        feature_names=top20_names,
        show=False,
    )
    plt.tight_layout()
    plt.savefig(EVAL_DIR / "shap_sugars.png", dpi=150)
    plt.close()
    print(f"\nSaved SHAP summary plot to {EVAL_DIR / 'shap_sugars.png'}")

    total_mb = sum(p.stat().st_size for p in MODEL_DIR.glob("*.txt")) / (1024 * 1024)
    print(f"Saved models to {MODEL_DIR} (total size: {total_mb:.2f} MB)")


if __name__ == "__main__":
    main()
