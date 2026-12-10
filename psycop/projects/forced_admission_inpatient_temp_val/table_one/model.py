import pathlib
from dataclasses import dataclass
from tempfile import mkdtemp
from typing import Any

import polars as pl

from psycop.common.global_utils.cache import shared_cache
from psycop.common.global_utils.mlflow.mlflow_data_extraction import PsycopMlflowRun
from psycop.common.model_training_v2.config.config_utils import resolve_and_fill_config
from psycop.common.model_training_v2.loggers.terminal_logger import TerminalLogger
from psycop.common.model_training_v2.trainer.preprocessing.pipeline import (
    BaselinePreprocessingPipeline,
)
from psycop.common.types.validated_frame import ValidatedFrame


@dataclass(frozen=True)
class TableOneModel(ValidatedFrame[pl.DataFrame]):
    outcome_col_name: str
    sex_col_name: str
    dataset_col_name: str = "dataset"
    pred_time_uuid_col_name: str = "pred_time_uuid"


# -----------------------------
# Helpers
# -----------------------------


def _preprocessed_data(data_path: str, pipeline: BaselinePreprocessingPipeline) -> pl.DataFrame:
    """Load and apply preprocessing pipeline."""
    data = pl.scan_parquet(data_path)
    processed = pipeline.apply(data)

    processed = pl.from_pandas(processed)

    return processed


def _load_with_dataset_label(
    data_path: str, pipeline: BaselinePreprocessingPipeline, dataset_name: str
) -> pl.DataFrame:
    """Load, preprocess and attach dataset label."""
    df = _preprocessed_data(data_path, pipeline)
    return df.with_columns(pl.lit(dataset_name).alias("dataset"))


def _load_raw_with_dataset_label(
    data_path: str, dataset_name: str | None = None, value_mapping: dict[str, str] | None = None
) -> pl.DataFrame:
    """Load raw data (NO preprocessing).

    If dataset_name is given, every row is labelled with it (overwriting any
    existing "dataset" column). If it is None, the file's own "dataset" column
    is kept, optionally renamed through value_mapping.
    """
    df = pl.read_parquet(data_path)

    if dataset_name is not None:
        return df.with_columns(pl.lit(dataset_name).alias("dataset"))

    if "dataset" not in df.columns:
        raise ValueError(f"No 'dataset' column in {data_path}. Columns: {df.columns}")

    label = pl.col("dataset").cast(pl.String)
    if value_mapping:
        label = label.replace(value_mapping)
    return df.with_columns(label.alias("dataset"))


def _clean_pipeline(pipeline: BaselinePreprocessingPipeline) -> BaselinePreprocessingPipeline:
    """Remove column-filtering steps that would break Table 1."""
    pipeline.steps = [
        step for step in pipeline.steps if "column" not in step.__class__.__name__.lower()
    ]
    return pipeline


def _load_preprocessed_splits(
    cfg: Any, train_path: str, val_path: str, test_path: str | None = None
) -> list[pl.DataFrame]:
    """Resolve pipelines from config and load train/val(/test) with preprocessing applied.

    The test file is processed with the validation pipeline.
    """
    # Write config to temp file for resolver
    tmp_cfg = pathlib.Path(mkdtemp()) / "tmp.cfg"
    cfg.to_disk(tmp_cfg)

    from psycop.common.model_training_v2.config.populate_registry import populate_baseline_registry

    populate_baseline_registry()

    filled = resolve_and_fill_config(tmp_cfg, fill_cfg_with_defaults=True)

    training_pipeline: BaselinePreprocessingPipeline = filled[
        "trainer"
    ].training_preprocessing_pipeline
    validation_pipeline: BaselinePreprocessingPipeline = filled[
        "trainer"
    ].validation_preprocessing_pipeline

    # Optional logging
    training_pipeline._logger = TerminalLogger()  # type: ignore
    validation_pipeline._logger = TerminalLogger()  # type: ignore

    training_pipeline = _clean_pipeline(training_pipeline)
    validation_pipeline = _clean_pipeline(validation_pipeline)

    frames = [
        _load_with_dataset_label(train_path, training_pipeline, "train_val"),
        _load_with_dataset_label(val_path, validation_pipeline, "temp_val"),
    ]

    if test_path is not None:
        frames.append(_load_with_dataset_label(test_path, validation_pipeline, "test"))

    return frames


# -----------------------------
# Main entry
# -----------------------------


@shared_cache().cache
def table_one_model(
    run: PsycopMlflowRun,
    sex_col_name: str,
    apply_preprocessing: bool = True,
    test_path: str | None = None,
) -> TableOneModel:
    cfg = run.get_config()

    # Paths from config
    train_path = cfg["trainer"]["training_data"]["paths"][0]
    val_path = cfg["trainer"]["validation_data"]["paths"][0]

    if apply_preprocessing:
        frames = _load_preprocessed_splits(cfg, train_path, val_path, test_path)
    else:
        # Training file already carries the train/test split in its "dataset" column
        frames = [
            _load_raw_with_dataset_label(train_path, dataset_name="train_val"),
            _load_raw_with_dataset_label(val_path, dataset_name="temp_val"),
        ]
        if test_path is not None:
            frames.append(_load_raw_with_dataset_label(test_path, dataset_name="test"))

    # vertical_relaxed so small dtype differences between splits don't error
    combined = pl.concat(frames, how="diagonal_relaxed")

    # Feature engineering for Table 1
    if "pred_age_days_fallback_0" in combined.columns:
        combined = combined.with_columns(
            (pl.col("pred_age_days_fallback_0") / 365.25).alias("pred_age_in_years")
        )

    combined = combined.rename({"prediction_time_uuid": "pred_time_uuid"})

    return TableOneModel(
        combined,
        allow_extra_columns=True,
        outcome_col_name=cfg["trainer"]["training_outcome_col_name"],
        sex_col_name=sex_col_name,
    )


def table_one_model_no_preprocessing(
    run: PsycopMlflowRun, sex_col_name: str, test_path: str | None = None
) -> TableOneModel:
    """Convenience wrapper: Table 1 model without any preprocessing."""
    return table_one_model(run, sex_col_name, apply_preprocessing=False, test_path=test_path)
