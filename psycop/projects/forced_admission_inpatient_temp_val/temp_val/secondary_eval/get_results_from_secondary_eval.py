"""
Extract AUROC results for the three secondary temporal-validation analyses
(cumulative_training, expanding_retrospective, recency) from MLflow into a
single table
"""

from __future__ import annotations

import re
import sys
from typing import Any

import polars as pl

from psycop.common.global_utils.mlflow.mlflow_data_extraction import MlflowClientWrapper

# ---------------------------------------------------------------------------
# CONFIG
# ---------------------------------------------------------------------------

ANALYSIS_NAMES = ["cumulative_training", "expanding_retrospective", "recency"]

EXPERIMENT_NAME_TEMPLATE = "inv_admission_temp_val, {analysis_name}"

METRIC_NAME = "BinaryAUROC"

SAVE_PATH_CSV = "E:/shared_resources/forced_admissions_inpatient_temp_val/eval/tables/secondary_analyses/secondary_analyses_results.csv"
SAVE_PATH_XLSX = "E:/shared_resources/forced_admissions_inpatient_temp_val/eval/tables/secondary_analyses/secondary_analyses_results.xlsx"

# Matches: cumulative_training_train_2014-01-01_2023-12-31_eval_2024-01-01_2024-12-16
RUN_NAME_PATTERN = re.compile(
    r"^(?P<analysis>.+)_train_(?P<train_start>\d{4}-\d{2}-\d{2})_(?P<train_end>\d{4}-\d{2}-\d{2})"
    r"_eval_(?P<eval_start>\d{4}-\d{2}-\d{2})_(?P<eval_end>\d{4}-\d{2}-\d{2})$"
)


def parse_run_name(run_name: str) -> dict[str, str] | None:
    match = RUN_NAME_PATTERN.match(run_name)
    if not match:
        return None
    return {
        "train_start": match.group("train_start"),
        "train_end": match.group("train_end"),
        "eval_start": match.group("eval_start"),
        "eval_end": match.group("eval_end"),
    }


def extract_results() -> pl.DataFrame:
    all_rows: list[dict[str, Any]] = []
    unmatched_runs: list[str] = []
    missing_metric_runs: list[str] = []
    seen_metric_names: set[str] = set()

    for analysis_name in ANALYSIS_NAMES:
        experiment_name = EXPERIMENT_NAME_TEMPLATE.format(analysis_name=analysis_name)

        try:
            metrics_frame = MlflowClientWrapper().get_all_metrics_for_experiment(
                experiment_name=experiment_name
            )
        except Exception as e:  # experiment missing, no runs, etc.
            print(f"[warn] Could not load experiment '{experiment_name}': {e}", file=sys.stderr)
            continue

        metrics_long = metrics_frame.frame  # long df: run_name, metric, value
        seen_metric_names.update(metrics_long["metric"].unique().to_list())

        run_names = metrics_long["run_name"].unique().to_list()
        for run_name in run_names:
            date_parts = parse_run_name(run_name)
            if date_parts is None:
                unmatched_runs.append(run_name)
                continue

            value_row = metrics_long.filter(
                (pl.col("run_name") == run_name) & (pl.col("metric") == METRIC_NAME)
            )
            if value_row.height == 0:
                missing_metric_runs.append(run_name)
                auroc = None
            else:
                auroc = value_row["value"].item()

            all_rows.append({"analysis": analysis_name, **date_parts, "auroc": auroc})

    if unmatched_runs:
        print(
            f"[warn] {len(unmatched_runs)} run(s) didn't match the expected name pattern "
            f"and were skipped, e.g.: {unmatched_runs[:3]}",
            file=sys.stderr,
        )

    if missing_metric_runs:
        print(
            f"[warn] {len(missing_metric_runs)} run(s) had no '{METRIC_NAME}' metric.",
            file=sys.stderr,
        )
        print(f"[hint] Metric names actually found: {sorted(seen_metric_names)}", file=sys.stderr)

    if not all_rows:
        return pl.DataFrame()

    df = pl.DataFrame(all_rows)
    return df.sort(["analysis", "train_start", "eval_start"])


if __name__ == "__main__":
    df = extract_results()

    if df.is_empty():
        print("No matching runs found. Check experiment names and tracking URI.", file=sys.stderr)
        sys.exit(1)

    print(df)

    df = df.to_pandas()
    df.to_csv(SAVE_PATH_CSV, index=False)
    df.to_excel(SAVE_PATH_XLSX, index=False)
    print(f"\nSaved table to {SAVE_PATH_CSV} and {SAVE_PATH_XLSX}")
