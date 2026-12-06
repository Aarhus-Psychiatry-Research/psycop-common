# Script for running hyperparametertuning from baseline configuration
from pathlib import Path

from psycop.common.model_training_v2.config.config_utils import PsycopConfig
from psycop.common.model_training_v2.config.populate_registry import populate_baseline_registry
from psycop.common.model_training_v2.hyperparameter_suggester.optuna_hyperparameter_search import (
    OptunaHyperParameterOptimization,
)
from psycop.projects.forced_admission_inpatient.training.populate_fai_registry import (
    populate_with_fai_registry,
)


def hyperparameter_search_feature_types(
    cfg: PsycopConfig,
    run_name: str,
    feature_type: str,
    feature_set_name: str = "2026_full_feature_set_with_sentence_transformers_and_tfidf_750/2026_full_feature_set.parquet",
):
    "Run hyperparameter search for different feature types (structured, text, or both) based on the provided configuration."
    cfg.mut("logger.*.mlflow.experiment_name", f"{run_name}")

    cfg.mut(
        "logger.*.disk_logger.run_path",
        f"E:/shared_resources/forced_admissions_inpatient/model_training/{run_name}",
    )

    cfg.mut(
        "trainer.training_data.paths",
        [f"E:/shared_resources/forced_admissions_inpatient/flattened_datasets/{feature_set_name}"],
    )

    if feature_type == "structured":
        cfg.add(
            "trainer.preprocessing_pipeline.*.structured_feature_filter",
            {"@preprocessing": "regex_column_blacklist", "*": [".+_(tfidf).+", ".+_(sent_emb).+"]},
        )
    elif feature_type == "tfidf":
        cfg.add(
            "trainer.preprocessing_pipeline.*.tfidf_feature_filter",
            {
                "@preprocessing": "filter_columns_within_subset",
                "subset_rule": "pred_",
                "keep_matching": ".+_(tfidf|sex|age_in_).+",
            },
        )
    elif feature_type == "sent":
        cfg.add(
            "trainer.preprocessing_pipeline.*.sent_feature_filter",
            {
                "@preprocessing": "filter_columns_within_subset",
                "subset_rule": "pred_",
                "keep_matching": ".+_(sent_emb|sex|age_in_).+",
            },
        )

    OptunaHyperParameterOptimization().from_cfg(
        cfg,
        study_name=cfg.retrieve("logger.*.mlflow.experiment_name") + "_",
        n_trials=300,
        n_jobs=5,
        direction="maximize",
        catch=(Exception,),
        custom_populate_registry_fn=None,
    )


if __name__ == "__main__":
    populate_baseline_registry()
    populate_with_fai_registry()

    feature_sets = ["structured", "sent", "tfidf", "all"]

    for feature_set in feature_sets:
        run_name = f"involuntary_adm_{feature_set}_features"

        hyperparameter_search_feature_types(
            PsycopConfig().from_disk(Path(__file__).parent / "hyperparam_cfg_xgboost.cfg"),
            run_name=run_name,
            feature_type=feature_set,
        )
