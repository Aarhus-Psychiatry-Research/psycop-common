from typing import Optional

from joblib import Parallel, delayed

from psycop.common.global_utils.mlflow.mlflow_data_extraction import MlflowClientWrapper
from psycop.common.model_training_v2.config.baseline_pipeline import train_baseline_model_from_cfg
from psycop.common.model_training_v2.config.config_utils import PsycopConfig
from psycop.common.model_training_v2.config.populate_registry import populate_baseline_registry


def eval_stratified_split(
    cfg: PsycopConfig,
    training_end_date: str,
    evaluation_interval: tuple[str, str],
    experiment_name: str,
    test_data_path: Optional[list[str]] = None,
) -> float | None:
    if test_data_path is None:
        test_data_path = [
            "E:/shared_resources/forced_admissions_inpatient/flattened_datasets/2026_full_feature_set_with_sentence_transformers_and_tfidf_750/2026_full_feature_set.parquet"
        ]
    test_run_experiment_name = f"{experiment_name}_best_run_temporal"

    test_run_path = (
        "E:/shared_resources/"
        + "/forced_admissions_inpatient"
        + "/eval_runs/"
        + test_run_experiment_name
    )

    outcome_col_name: str = cfg.retrieve("trainer.outcome_col_name")

    preprocessing_pipeline = cfg.rem(
        "trainer.preprocessing_pipeline.*.temporal_col_filter"
    ).retrieve("trainer.preprocessing_pipeline")

    # Setup for experiment
    cfg = (
        cfg.mut("logger.*.mlflow.experiment_name", test_run_experiment_name)
        .add(
            "logger.*.mlflow.run_name",
            f"{training_end_date}_{evaluation_interval[0]}_{evaluation_interval[1]}",
        )
        .mut("logger.*.disk_logger.run_path", test_run_path)
        .mut("trainer.@trainers", "split_trainer_separate_preprocessing")
        .rem("trainer.outcome_col_name")  # Separate for train and test later
        .rem("trainer.preprocessing_pipeline")  # Separate for train and test
        .rem("trainer.n_splits")  # Not needed for splits
    )

    # Handle training set setup
    cfg = (
        cfg.add("trainer.training_outcome_col_name", outcome_col_name)
        .add("trainer.training_preprocessing_pipeline", preprocessing_pipeline)
        .add(
            "trainer.training_preprocessing_pipeline.*.date_filter",
            {
                "@preprocessing": "date_filter",
                "column_name": "timestamp",
                "threshold_date": training_end_date,
                "direction": "before",
            },
        )
        .add(
            "trainer.training_preprocessing_pipeline.*.temporal_col_filter",
            {"@preprocessing": "temporal_col_filter"},
        )
        # train and eval across all splits
        .mut(
            "trainer.training_preprocessing_pipeline.*.split_filter.splits_to_keep",
            ["train", "val", "test"],
        )
    )

    # Handle validation set setup
    cfg = (
        cfg.add(  # Handle validation dataset
            "trainer.validation_data", cfg.retrieve("trainer.training_data")
        )
        .add("trainer.validation_outcome_col_name", outcome_col_name)
        .add("trainer.validation_preprocessing_pipeline", preprocessing_pipeline)
        .add(
            "trainer.validation_preprocessing_pipeline.*.date_filter_start",
            {
                "@preprocessing": "date_filter",
                "column_name": "timestamp",
                "threshold_date": evaluation_interval[0],
                "direction": "after-inclusive",
            },
        )
        .add(
            "trainer.validation_preprocessing_pipeline.*.date_filter_end",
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
        # train and eval across all splits
        .mut(
            "trainer.validation_preprocessing_pipeline.*.split_filter.splits_to_keep",
            ["train", "val", "test"],
        )
    )

    return train_baseline_model_from_cfg(cfg)


def evaluate_model_and_year(
    experiment_name: str, train_end_year: int
) -> tuple[int, dict[int, float | None]]:
    evaluation_years = range(train_end_year, 22)
    year_aurocs = {
        y: eval_stratified_split(
            MlflowClientWrapper()
            .get_best_run_from_experiment(
                experiment_name=experiment_name, metric="all_oof_BinaryAUROC"
            )
            .get_config(),
            experiment_name=experiment_name,
            training_end_date=f"20{train_end_year}-01-01",
            evaluation_interval=(f"20{y}-01-01", f"20{y}-12-31"),
        )
        for y in evaluation_years
    }
    return train_end_year, year_aurocs


if __name__ == "__main__":
    populate_baseline_registry()
    experiment_names = ["inv_adm_log_reg_all_features_v2"]
    train_end_years = range(15, 21)

    # Create a list of all combinations of experiments and train_end_year
    combinations = [
        (experiment_name, train_end_year)
        for experiment_name in experiment_names
        for train_end_year in train_end_years
    ]

    # Evaluate the first combination sequentially
    first_experiment, first_train_end_year = combinations[0]

    results = [
        evaluate_model_and_year(
            experiment_name=first_experiment, train_end_year=first_train_end_year
        )
    ]

    # Evaluate the remaining combinations in parallel
    # (15 workers)
    results.extend(
        Parallel(n_jobs=15)(
            delayed(evaluate_model_and_year)(
                experiment_name=experiment_name, train_end_year=train_end_year
            )
            for experiment_name, train_end_year in combinations[1:]
        )  # type: ignore
    )
