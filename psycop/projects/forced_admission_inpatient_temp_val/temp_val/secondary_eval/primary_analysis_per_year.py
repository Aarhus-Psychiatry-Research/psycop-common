"""Secondary analysis: static model evaluated on each subsequent year.

Uses the same config as the primary analysis (static model trained up to
2021), but evaluates it separately on each calendar year 2021-2024 instead of
on the full temporal split. Shows how performance of a fixed model changes
over time. The primary analysis script is left untouched.
"""

from pathlib import Path

from psycop.common.model_training_v2.config.baseline_pipeline import train_baseline_model_from_cfg
from psycop.common.model_training_v2.config.config_utils import PsycopConfig

ANALYSIS_NAME = "static_per_year"

# First and last evaluation year (two digits).
FIRST_EVAL_YEAR = 21 #The temp val dataset is generated with MIN_DATE = 2021-06-01
LAST_EVAL_YEAR = 24

# The final year is truncated so the 180-day outcome lookahead stays inside
# the available data. Should match the end date of the primary analysis.
# Note: the "before" date_filter direction is exclusive.
LAST_EVAL_YEAR_END_DATE = "2024-12-16"


def evaluation_interval_for_year(eval_year: int) -> tuple[str, str]:
    """Full-calendar-year evaluation interval for `eval_year`.

    e.g. eval_year=22 -> ("2022-01-01", "2022-12-31"). LAST_EVAL_YEAR ends at
    LAST_EVAL_YEAR_END_DATE instead of December 31st.
    """
    start_date = f"20{eval_year:02d}-01-01"
    if eval_year == LAST_EVAL_YEAR:
        return (start_date, LAST_EVAL_YEAR_END_DATE)
    return (start_date, f"20{eval_year:02d}-12-31")


def eval_on_year(
    model: str,
    cfg: PsycopConfig,
    eval_year: int,
    evaluation_interval: tuple[str, str],
) -> float | None:
    """Run the primary setup, with validation restricted to `evaluation_interval`."""
    experiment_name = f"inv_admission_temp_val_{model}_{ANALYSIS_NAME}_20{eval_year:02d}"

    run_path = (
        "E:/shared_resources/forced_admissions_inpatient_temp_val/" f"eval_runs/{experiment_name}"
    )

    if Path(run_path).exists():
        while True:
            response = input(f"Path '{run_path}' exists. Overwrite? (yes/no): ")

            if response.lower() in ["no", "n"]:
                print("Process stopped.")
                return None

            if response.lower() in ["yes", "y"]:
                print("Content may be overwritten.")
                break

            print("Invalid response. Please enter yes/no.")

    # The timestamp column is removed by temporal_col_filter, so the date
    # filters must come before it: remove it, add the filters, re-add it last.
    cfg = (
        cfg.mut("logger.*.mlflow.experiment_name", experiment_name)
        .mut("logger.*.disk_logger.run_path", run_path)
        .mut("trainer.@trainers", "split_trainer_separate_preprocessing")
        .rem("trainer.validation_preprocessing_pipeline.*.temporal_col_filter")
        .add(
            "trainer.validation_preprocessing_pipeline.*.yearly_date_filter_start",
            {
                "@preprocessing": "date_filter",
                "column_name": "timestamp",
                "threshold_date": evaluation_interval[0],
                "direction": "after-inclusive",
            },
        )
        .add(
            "trainer.validation_preprocessing_pipeline.*.yearly_date_filter_end",
            {
                "@preprocessing": "date_filter",
                "column_name": "timestamp",
                "threshold_date": evaluation_interval[1],
                "direction": "before",
            },
        )
        .add(
            "trainer.validation_preprocessing_pipeline.*.temporal_col_filter",
            {"@preprocessing": "temporal_col_filter"},
        )
    )

    return train_baseline_model_from_cfg(cfg)


if __name__ == "__main__":
    model = "primary_eval_xgboost_full_feature_set"
    config_path = Path(__file__).parent.parent / "primary_eval" / "configs" / f"{model}.cfg"

    aurocs = {}
    for eval_year in range(FIRST_EVAL_YEAR, LAST_EVAL_YEAR + 1):
        interval = evaluation_interval_for_year(eval_year)
        aurocs[interval] = eval_on_year(
            model=model,
            cfg=PsycopConfig().from_disk(config_path),
            eval_year=eval_year,
            evaluation_interval=interval,
        )

    print(aurocs)