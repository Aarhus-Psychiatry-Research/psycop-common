from pathlib import Path

import pandas as pd


def load_and_merge_feature_sets(base_path: str | Path, new_name: str) -> pd.DataFrame:
    """
    Load train, validation, and test parquet files from a base path,
    concatenate them vertically, save the merged parquet file,
    and return the merged DataFrame.
    """
    base_path = Path(base_path)
    feature_sets = ["train", "val", "test"]

    df_list = []

    for feature_set in feature_sets:
        file_path = base_path / f"{feature_set}.parquet"
        if not file_path.exists():
            raise FileNotFoundError(f"Missing file: {file_path}")

        df_list.append(pd.read_parquet(file_path))

    # Stack/concat vertically
    merged_df = pd.concat(df_list, axis=0, ignore_index=True)

    # Save final merged df
    output_path = base_path / f"{new_name}.parquet"
    merged_df.to_parquet(output_path)

    return merged_df


if __name__ == "__main__":
    FEATURE_SET_DIR = Path(
        "E:/shared_resources/forced_admissions_inpatient/flattened_datasets/2026_full_feature_set_with_sentence_transformers_and_tfidf_750"
    )

    merged = load_and_merge_feature_sets(FEATURE_SET_DIR, "2026_full_feature_set")

    LIMITED_FEATURE_SET_DIR = Path(
        "E:/shared_resources/forced_admissions_inpatient/flattened_datasets/2026_limited_features_set_demographics_diagnoses"
    )

    limited_merged = load_and_merge_feature_sets(
        LIMITED_FEATURE_SET_DIR, "2026_limited_feature_set"
    )

    NO_WASHOUT_FEATURE_SET_DIR = Path(
        "E:/shared_resources/forced_admissions_inpatient/flattened_datasets/2026_full_feature_set_with_sentence_transformers_and_tfidf_750_no_washout"
    )

    no_washout_merged = load_and_merge_feature_sets(
        NO_WASHOUT_FEATURE_SET_DIR, "2026_full_feature_set_no_washout"
    )

    print("Done merging feature sets!")
