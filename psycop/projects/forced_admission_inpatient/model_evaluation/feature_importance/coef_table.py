# type: ignore
import re
from pathlib import Path

import joblib
import pandas as pd
import polars as pl
from sklearn.pipeline import Pipeline

from psycop.common.global_utils.paths import OVARTACI_SHARED_DIR


def load_vocab(path: Path) -> pl.DataFrame:
    """Load a .parquet vocabulary file (Word -> Index) into a Polars DataFrame."""
    vocab = pl.read_parquet(path)

    vocab = vocab.rename({vocab.columns[0]: "Word", vocab.columns[1]: "Index"})

    # Ensure correct dtypes
    vocab = vocab.with_columns([pl.col("Word").cast(pl.Utf8), pl.col("Index").cast(pl.Int64)])

    return vocab


def fa_inpatient_parse_static_feature(full_string: str) -> str:
    """Takes a static feature name and returns a human readable version of it."""
    feature_name = full_string.replace("pred_pred_", "")

    feature_capitalised = feature_name[0].upper() + feature_name[1:]

    manual_overrides = {"age_in_years": "Age", "sex_female": "Female"}

    if feature_capitalised in manual_overrides:
        feature_capitalised = manual_overrides[feature_capitalised]
    return feature_capitalised


def fa_inpatient_parse_temporal_feature(full_string: str) -> str:
    feature_name = re.findall(r"pred_(?:pred_)?(.*)?_within", full_string)[0]
    if "_" in feature_name:
        words = feature_name.split("_")
        words[0] = words[0].capitalize()
        feature_name = " ".join(word for word in words)
    else:
        feature_name = feature_name.capitalize()

    lookbehind = re.findall(r"within_(.*)?_days", full_string)[0]
    resolve_multiple = re.findall(r"days_(.*)?_fallback", full_string)[0]

    if "Tfidf" in feature_name:
        vocab_path = (
            OVARTACI_SHARED_DIR
            / "text_models"
            / "vocabulary_lists"
            / "vocabulary_list_tfidf_psycop_train_all_sfis_preprocessed_sfi_type_all_sfis_ngram_range_12_max_df_095_min_df_2_max_features_750.parquet"
        )

        vocab = load_vocab(vocab_path)

        # Extract index from feature name, e.g. "Tfidf_1234_mean" → "1234"
        tfidf_idx = int(re.search(r"(\d+)", feature_name).group(0))

        # Lookup word from vocabulary
        tfidf_word = vocab.filter(pl.col("Index") == tfidf_idx)["Word"][0]

        # Replace index with the actual word
        feature_name = re.sub(str(tfidf_idx), tfidf_word, feature_name)

    output_string = f"{feature_name} {lookbehind}-day {resolve_multiple} "
    return output_string


def fa_inpatient_feature_name_to_readable(full_string: str) -> str:
    if "within" not in full_string:
        output_string = fa_inpatient_parse_static_feature(full_string)
    else:
        output_string = fa_inpatient_parse_temporal_feature(full_string=full_string)
    return output_string


def fa_inpatient_generate_feature_coefficients_table(
    pipeline: Pipeline, clf_model_name: str = "classifier"
) -> pd.DataFrame:
    # Get feature coefficients
    standard_coefs = pipeline.named_steps[clf_model_name].coef_

    feature_names = pipeline.feature_names_in_

    try:
        support_mask = pipeline.named_steps["feature_selection"].get_support()
        selected_feature_names = feature_names[support_mask]

    except KeyError:
        selected_feature_names = feature_names  # type: ignore

    # Create a DataFrame to store the feature names and their corresponding gain
    feature_table = pl.DataFrame(
        {"Feature Name": selected_feature_names, "Coefficient": standard_coefs[0]}
    )

    feature_table = feature_table.sort("Coefficient", descending=True)
    top_bottom_features = feature_table.tail(50)
    top_top_features = feature_table.head(50)

    top_100_features = (
        pl.concat([top_top_features, top_bottom_features])
        .sort("Coefficient", descending=True)
        .with_columns(
            pl.col("Feature Name").apply(lambda x: fa_inpatient_feature_name_to_readable(x))
        )
    )

    pd_df = top_100_features.to_pandas()

    return pd_df


def fa_inpatient_feature_coefficients_table_facade(pipeline: Pipeline, output_dir: Path) -> None:
    feat_coef = fa_inpatient_generate_feature_coefficients_table(
        pipeline=pipeline, clf_model_name="classifier"
    )
    pl.Config.set_tbl_rows(100)
    (output_dir / "feature_coefficients.html").write_text(feat_coef.to_html())


if __name__ == "__main__":
    experiment_name = "inv_adm_log_reg_all_features"
    eval_dir = f"E:/shared_resources/forced_admissions_inpatient/eval_runs/{experiment_name}_best_run_evaluated_on_test"
    pipeline = joblib.load(Path(eval_dir) / "sklearn_pipe.pkl")

    feat_coefs = fa_inpatient_feature_coefficients_table_facade(
        pipeline=pipeline, output_dir=Path(f"{eval_dir}/tables")
    )
