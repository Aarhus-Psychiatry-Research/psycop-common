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


def hyperparameter_search_different_lookaheads(
    cfg: PsycopConfig,
    run_name: str,
    lookahead: int = 365,
    feature_set_name: str = "2026_full_feature_set_with_sentence_transformers_and_tfidf_750/2026_full_feature_set.parquet",
):
    cfg.mut("logger.*.mlflow.experiment_name", f"{run_name}")

    cfg.mut(
        "logger.*.disk_logger.run_path",
        f"E:/shared_resources/forced_admissions_inpatient/model_training/{run_name}",
    )

    cfg.mut("trainer.outcome_col_name",
            f"outc_forced_admissions_within_{lookahead}_days_maximum_fallback_0_dichotomous",)

    cfg.mut(
        "trainer.training_data.paths",
        [f"E:/shared_resources/forced_admissions_inpatient/flattened_datasets/{feature_set_name}"],
    )

    cfg.mut("trainer.preprocessing_pipeline.*.outcome_selector.keep_matching", f".+{lookahead}.+")

    OptunaHyperParameterOptimization().from_cfg(
        cfg,
        study_name=cfg.retrieve("logger.*.mlflow.experiment_name") + "_",
        n_trials=300,
        n_jobs=5,
        direction="maximize",
        catch=(Exception,),
        custom_populate_registry_fn=None,
    )


def hyperparameter_search_different_feature_sets(
    cfg: PsycopConfig,
    run_name: str,
    feature_set_name: str = "2026_limited_features_set_demographics_diagnoses/2026_limited_feature_set.parquet",
):
    cfg.mut("logger.*.mlflow.experiment_name", f"{run_name}")

    cfg.mut(
        "logger.*.disk_logger.run_path",
        f"E:/shared_resources/forced_admissions_inpatient/model_training/{run_name}",
    )

    cfg.mut(
        "trainer.training_data.paths",
        [f"E:/shared_resources/forced_admissions_inpatient/flattened_datasets/{feature_set_name}"],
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

    # feature_sets = ["structured", "sent", "tfidf", "all"]

    # for feature_set in feature_sets:
    #     run_name = f"inv_adm_{feature_set}_features"

    #     hyperparameter_search_feature_types(
    #         PsycopConfig().from_disk(Path(__file__).parent / "hyperparam_cfg_xgboost.cfg"),
    #         run_name=run_name,
    #         feature_type=feature_set,
    #     )

    lookaheads = [90, 365]

    for lookahead in lookaheads:
        run_name = f"inv_adm_{lookahead}_lookahead_all_features"

        hyperparameter_search_different_lookaheads(
            PsycopConfig().from_disk(Path(__file__).parent / "hyperparam_cfg_xgboost.cfg"),
            run_name=run_name,
            lookahead=lookahead,
        )

    run_name = "inv_adm_lim_features"
    feature_set_name = (
        "2026_limited_features_set_demographics_diagnoses/2026_limited_feature_set.parquet"
    )

    hyperparameter_search_different_feature_sets(
        PsycopConfig().from_disk(Path(__file__).parent / "hyperparam_cfg_xgboost.cfg"),
        run_name=run_name,
        feature_set_name=feature_set_name,
    )

    run_name = "inv_adm_no_washout"
    feature_set_name = "2026_full_feature_set_with_sentence_transformers_and_tfidf_750_no_washout/2026_full_feature_set_no_washout.parquet"

    hyperparameter_search_different_feature_sets(
        PsycopConfig().from_disk(Path(__file__).parent / "hyperparam_cfg_xgboost.cfg"),
        run_name=run_name,
        feature_set_name=feature_set_name,
    )
