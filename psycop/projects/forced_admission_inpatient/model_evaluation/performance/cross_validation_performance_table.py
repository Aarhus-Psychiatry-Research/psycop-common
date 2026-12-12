from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
from scipy import stats

from psycop.common.global_utils.mlflow.mlflow_data_extraction import MlflowClientWrapper


def get_training_data_stats(
    flattened_df_dir: str,
    outcome_col: str,
    lookahead_days: int,
    splits: tuple[str, ...] = ("train", "val"),
    timestamp_col: str = "timestamp",
    predictor_prefix: str = "pred",
    age_col: str | None = None,
    min_age: float = 18,
) -> dict[str, int]:
    """Count rows, outcomes and predictors in the training data (train + val splits).

    Reads `<flattened_df_dir>/<split>.parquet` for each split. Test is never included.

    Args:
        flattened_df_dir: Folder with the train/val/test parquet files.
        outcome_col: Outcome column. If it is a datetime column (e.g. a timestamp that is
            null when there is no outcome) outcomes are the non-null rows, otherwise the
            column is summed (binary 0/1 outcome).
        lookahead_days: Rows within this many days of the latest timestamp are dropped.
        splits: Splits that make up the training data.
        timestamp_col: Prediction time column.
        predictor_prefix: Columns starting with this prefix are counted as predictors.
        age_col: Age column. If None, the first column starting with "pred_age_in_years" is used.
        min_age: Rows with a lower age are dropped.
    """
    lf = pl.concat(
        [pl.scan_parquet(Path(flattened_df_dir) / f"{split}.parquet") for split in splits],
        how="vertical_relaxed",
    )
    # collect_schema() only exists in newer Polars versions; fall back to .schema on older ones
    schema = lf.collect_schema() if hasattr(lf, "collect_schema") else lf.schema
    column_names = list(schema)  # .schema is a plain dict on older Polars, so avoid .names()

    if outcome_col not in column_names:
        raise KeyError(f"Outcome column '{outcome_col}' not found in {flattened_df_dir}")

    n_predictors = sum(col.startswith(predictor_prefix) for col in column_names)

    if age_col is None:
        age_cols = [col for col in column_names if col.startswith("pred_age_in_years")]
        if not age_cols:
            raise KeyError(f"No age column (pred_age_in_years*) found in {flattened_df_dir}")
        age_col = age_cols[0]
    elif age_col not in column_names:
        raise KeyError(f"Age column '{age_col}' not found in {flattened_df_dir}")

    # Drop rows within the last `lookahead_days` of the data, where the outcome isn't fully observed
    end_of_data = lf.select(pl.col(timestamp_col).max()).collect().item()
    lf = lf.filter(pl.col(timestamp_col) <= end_of_data - timedelta(days=lookahead_days))

    # Keep only patients aged min_age or above
    lf = lf.filter(pl.col(age_col) >= min_age)

    if isinstance(schema[outcome_col], (pl.Datetime, pl.Date)):
        outcome_expr = pl.col(outcome_col).is_not_null().sum()
    else:
        outcome_expr = pl.col(outcome_col).cast(pl.Float64).fill_nan(None).sum()

    counts = lf.select(
        pl.len().alias("n_rows"), outcome_expr.cast(pl.Int64).alias("n_outcomes")
    ).collect()

    return {
        "n_rows": int(counts["n_rows"][0]),
        "n_outcomes": int(counts["n_outcomes"][0]),
        "n_predictors": n_predictors,
    }


def _fold_values(run_metrics: pl.DataFrame, pattern: str) -> list[float]:
    return (
        run_metrics.filter(pl.col("metric").str.contains(pattern))
        .select("value")
        .to_series()
        .cast(pl.Float64)
        .to_list()
    )


def cross_validation_performance_table(
    models_to_train: pd.DataFrame, models_descriptions: str | None = None
) -> pd.DataFrame:
    client = MlflowClientWrapper()
    rows = []

    for i in models_to_train.index:
        experiment_name = models_to_train["model_name"][i]

        # Step 1: Get best run by 'all_oof_BinaryAUROC'
        best_run = client.get_best_run_from_experiment(
            experiment_name=experiment_name,  # pyright: ignore
            metric="all_oof_BinaryAUROC",
        )

        run_name = best_run.name
        run_metrics = best_run.get_all_metrics().melt(id_vars="run_name", variable_name="metric")

        # Step 2: Get out-of-fold and within-fold AUROC metrics
        oof_aucs = _fold_values(run_metrics, "out_of_fold")
        within_fold_aucs = _fold_values(run_metrics, "within_fold")

        if not oof_aucs or not within_fold_aucs:
            print(f"⚠️ Missing OOF or within-fold metrics for run: {run_name}")
            continue

        # Step 3: Statistical metrics
        internal_auroc = np.mean(oof_aucs)
        apparent_auroc = np.mean(within_fold_aucs)
        std_dev_auroc = np.std(oof_aucs)  # use ddof=1 for the sample SD
        std_error_auroc = std_dev_auroc / np.sqrt(len(oof_aucs))
        dof = len(oof_aucs) - 1
        conf_interval = stats.t.interval(0.95, dof, loc=internal_auroc, scale=std_error_auroc)

        # Step 4: Training data size, outcomes and predictors
        data_stats = get_training_data_stats(
            flattened_df_dir=models_to_train["flattened_df_dir"][i],
            outcome_col=models_to_train["outcome_col"][i],
            lookahead_days=int(models_to_train["lookahead_days"][i]),
        )

        # Step 5: One row per model, so skipped runs can't misalign the table
        rows.append(
            {
                "Predictor set": models_to_train["pretty_model_name"][i],
                "Model type": models_to_train["pretty_model_type"][i],
                "Internal AUROC score": round(internal_auroc, 3),
                "95 percent confidence interval": f"[{round(conf_interval[0], 3)}:{round(conf_interval[1], 3)}]",
                "Standard deviation": round(std_dev_auroc, 3),
                "5-fold out-of-fold AUROC interval": f"{round(min(oof_aucs), 3)}-{round(max(oof_aucs), 3)}",
                "Apparent AUROC score": round(apparent_auroc, 3),
                "Model optimism": round(apparent_auroc - internal_auroc, 3),
                "Number of training examples": data_stats["n_rows"],
                "Number of outcomes": data_stats["n_outcomes"],
                "Number of predictors": data_stats["n_predictors"],
            }
        )

    df = pd.DataFrame(rows)
    EVAL_ROOT = Path("E:/shared_resources/forced_admissions_inpatient/eval")
    df.to_excel(EVAL_ROOT / f"{models_descriptions}cross_validation_table.xlsx", index=False)

    return df


if __name__ == "__main__":
    # Flattened dataset folder and outcome column used by each model.
    MAIN_DIR = "E:/shared_resources/forced_admissions_inpatient/flattened_datasets/2026_full_feature_set_with_sentence_transformers_and_tfidf_750"
    MAIN_OUTCOME = "timestamp_outcome__within_180_days_earliest_fallback_nan"

    pretty_names = [
        "Full predictor set",
        "Patient descriptors",
        "TF-IDF features",
        "Sentence transformer embeddings",
        "Diagnoses",
        "365 days lookahead - Full predictor set",
        "90 days lookahead - Full predictor set",
        "No washout - Full predictor set",
    ]

    # Same flattened dataset, but a different outcome timestamp column per lookahead
    OUTCOME_365 = "timestamp_outcome__within_365_days_earliest_fallback_nan"
    OUTCOME_90 = "timestamp_outcome__within_90_days_earliest_fallback_nan"

    # The no washout model uses its own flattened dataset
    NO_WASHOUT_DIR = "E:/shared_resources/forced_admissions_inpatient/flattened_datasets/2026_full_feature_set_with_sentence_transformers_and_tfidf_750_no_washout"

    # Lookahead (days) of each model, used to drop prediction times near the end of the data
    lookahead_days = [180, 180, 180, 180, 180, 365, 90, 180]

    flattened_df_dirs = [
        MAIN_DIR,
        MAIN_DIR,
        MAIN_DIR,
        MAIN_DIR,
        MAIN_DIR,
        MAIN_DIR,  # 365 days lookahead
        MAIN_DIR,  # 90 days lookahead
        NO_WASHOUT_DIR,
    ]
    outcome_cols = [
        MAIN_OUTCOME,
        MAIN_OUTCOME,
        MAIN_OUTCOME,
        MAIN_OUTCOME,
        MAIN_OUTCOME,
        OUTCOME_365,
        OUTCOME_90,
        MAIN_OUTCOME,  # no washout
    ]

    #### XGBOOST ####

    xg_df = pd.DataFrame(
        {
            "pretty_model_name": pretty_names,
            "model_name": [
                "inv_adm_all_features",
                "inv_adm_structured_features",
                "inv_adm_tfidf_features",
                "inv_adm_sent_features",
                "inv_adm_limited_diag_features",
                "inv_adm_365_lookahead_all_features",
                "inv_adm_90_lookahead_all_features",
                "inv_adm_no_washout",
            ],
            "pretty_model_type": ["XGBoost"] * 8,
            "flattened_df_dir": flattened_df_dirs,
            "outcome_col": outcome_cols,
            "lookahead_days": lookahead_days,
        }
    )

    cross_validation_performance_table(xg_df, "erratum_2026_models_xgboost_")

    #### ELASTIC NET ####

    en_df = pd.DataFrame(
        {
            "pretty_model_name": pretty_names,
            "model_name": [
                "inv_adm_log_reg_all_features",
                "inv_adm_log_reg_structured_features",
                "inv_adm_log_reg_tfidf_features",
                "inv_adm_log_reg_sent_features",
                "inv_adm_log_reg_limited_diag_features",
                "inv_adm_log_reg_365_lookahead_all_features",
                "inv_adm_log_reg_90_lookahead_all_features",
                "inv_adm_log_reg_no_washout",
            ],
            "pretty_model_type": ["Logistic regression"] * 8,
            "flattened_df_dir": flattened_df_dirs,
            "outcome_col": outcome_cols,
            "lookahead_days": lookahead_days,
        }
    )

    cross_validation_performance_table(en_df, "erratum_2026_elastic_net_")
