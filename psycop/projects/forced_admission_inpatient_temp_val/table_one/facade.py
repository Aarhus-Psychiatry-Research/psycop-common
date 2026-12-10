from pathlib import Path

from psycop.common.global_utils.mlflow.mlflow_data_extraction import (
    MlflowClientWrapper,
    PsycopMlflowRun,
)
from psycop.projects.forced_admission_inpatient_temp_val.table_one.model import table_one_model
from psycop.projects.forced_admission_inpatient_temp_val.table_one.view import fa_temp_val_table_one

ORIGINAL_TEST_PATH = "E:/shared_resources/forced_admissions_inpatient/flattened_datasets/full_feature_set_with_sentence_transformers_and_tfidf_750/test.parquet"


def table_one_facade(
    output_dir: Path,
    run: PsycopMlflowRun,
    sex_col_name: str = "pred_sex_female",
    test_path: str | None = ORIGINAL_TEST_PATH,
):
    output_dir = Path("E:/shared_resources/forced_admissions_inpatient_temp_val/eval")

    out_dir = output_dir / "tables"
    out_dir.mkdir(parents=True, exist_ok=True)

    variants = {
        # file suffix: apply_preprocessing
        "with_preprocessing": True,
        "without_preprocessing": False,
    }

    for suffix, apply_preprocessing in variants.items():
        model = table_one_model(
            run=run,
            sex_col_name=sex_col_name,
            apply_preprocessing=apply_preprocessing,
            test_path=test_path,  # same test file in both variants
        )
        view = fa_temp_val_table_one(model=model)

        view.to_excel(out_dir / f"table_1_fa_temp_val_{suffix}.xlsx")
        view.to_csv(out_dir / f"table_1_fa_temp_val_{suffix}.csv")


if __name__ == "__main__":
    table_one_facade(
        Path(__file__).parent,
        MlflowClientWrapper().get_run(
            "inv_admission_temp_val_primary_eval_xgboost_full_feature_set_evaluated_on_full_temporal_split_",
            "puzzled-fish-511",
        ),
    )
