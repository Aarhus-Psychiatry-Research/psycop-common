from typing import Union

import pandas as pd
import polars as pl

from psycop.projects.psychometrics.loaders.diagnoses import (
    bipolar_disorders_a_diagnosis,
    bipolar_disorders_b_diagnosis,
    manic_and_bipolar,
)
from psycop.projects.psychometrics.loaders.visits import (
    ambulatory_visits_psykometri_2025,
    physical_visits_psykometri_2025,
)
from psycop.projects.psychometrics.mania_rating_scales.cohort.outcome_specification.mania_rating_score import (
    get_mania_rating_scores,
)

# --------------------------------------------------------------
# RAW LOADERS
# --------------------------------------------------------------


def admissions_start(
    n_rows: Union[int, None] = None, return_value_as_visit_length_days: Union[bool, None] = False
) -> pd.DataFrame:
    return physical_visits_psykometri_2025(
        timestamp_for_output="start",
        visit_types=["admissions"],
        return_value_as_visit_length_days=return_value_as_visit_length_days,
        n_rows=n_rows,
        shak_code=6600,
        shak_sql_operator="=",
    )


def admissions_end(
    n_rows: Union[int, None] = None, return_value_as_visit_length_days: Union[bool, None] = False
) -> pd.DataFrame:
    return physical_visits_psykometri_2025(
        timestamp_for_output="end",
        visit_types=["admissions"],
        return_value_as_visit_length_days=return_value_as_visit_length_days,
        n_rows=n_rows,
        shak_code=6600,
        shak_sql_operator="=",
    )


def load_admissions() -> pl.LazyFrame:
    df_start = pl.from_pandas(admissions_start()).lazy()
    df_end = pl.from_pandas(admissions_end()).lazy()

    df_start = df_start.rename({"timestamp": "timestamp_start"})
    df_end = df_end.rename({"timestamp": "timestamp_end"})

    df_start = df_start.drop(["value"])
    df_end = df_end.drop(["value"])

    df_start = df_start.sort(["dw_ek_borger", "timestamp_start"])
    df_end = df_end.sort(["dw_ek_borger", "timestamp_end"])

    df = df_start.join_asof(
        df_end,
        left_on="timestamp_start",
        right_on="timestamp_end",
        by="dw_ek_borger",
        strategy="forward",
    )

    return df.filter(
        pl.col("timestamp_end").is_not_null()
        & (pl.col("timestamp_end") >= pl.col("timestamp_start"))
    )


def load_outpatient() -> pl.LazyFrame:
    df_pd = ambulatory_visits_psykometri_2025(
        shak_code=6600, shak_sql_operator="=", timestamps_only=True, timestamp_for_output="end"
    )

    return pl.from_pandas(df_pd).lazy().rename({"timestamp": "visit_timestamp"})


def load_mas() -> pl.LazyFrame:
    return (
        pl.from_pandas(get_mania_rating_scores())
        .lazy()
        .select([pl.col("dw_ek_borger"), pl.col("timestamp").alias("mania_rating_timestamp")])
        .unique(subset=["dw_ek_borger", "mania_rating_timestamp"])
    )


def get_global_min_mania_timestamp() -> pl.Expr:
    return load_mas().select(pl.col("mania_rating_timestamp").min()).collect().item()


def load_bipolar_a_diagnoses() -> pl.LazyFrame:
    return pl.from_pandas(bipolar_disorders_a_diagnosis()).lazy()


def load_bipolar_b_diagnoses() -> pl.LazyFrame:
    return pl.from_pandas(bipolar_disorders_b_diagnosis()).lazy()


def load_bipolar_diagnoses() -> pl.LazyFrame:
    return pl.from_pandas(manic_and_bipolar()).lazy()


# --------------------------------------------------------------
# INPATIENT PIPELINES
# --------------------------------------------------------------


def inpatient_a_pipeline() -> pl.LazyFrame:
    adm = load_admissions()
    dx_a = load_bipolar_a_diagnoses()
    mania = load_mas()
    global_min = get_global_min_mania_timestamp()

    dx_a_patients = dx_a.select("dw_ek_borger").unique()

    adm_f2a = (
        adm.join(dx_a_patients, on="dw_ek_borger", how="inner")
        .filter(pl.col("timestamp_start") >= pl.lit(global_min))
        .with_columns(
            (
                pl.col("dw_ek_borger").cast(pl.Utf8)
                + "_"
                + pl.col("timestamp_start").dt.strftime("%Y%m%d%H%M%S")
            ).alias("admission_id")
        )
        .unique(subset=["dw_ek_borger", "admission_id", "timestamp_start", "timestamp_end"])
    )

    joined = (
        adm_f2a.join(mania, on="dw_ek_borger", how="left")
        .filter(
            (pl.col("mania_rating_timestamp") >= pl.col("timestamp_start"))
            & (pl.col("mania_rating_timestamp") <= pl.col("timestamp_end"))
        )
        .with_columns(pl.lit("inpatient").alias("contact_type"))
    )

    agg = (
        joined.group_by(["dw_ek_borger", "admission_id", "timestamp_start", "timestamp_end"])
        .agg(pl.col("mania_rating_timestamp").count().alias("n_mania_rating"))
        .with_columns((pl.col("n_mania_rating") > 0).alias("has_mania_rating"))
    )

    base = adm_f2a.with_columns(pl.lit("inpatient").alias("contact_type"))

    return base.join(
        agg, on=["dw_ek_borger", "admission_id", "timestamp_start", "timestamp_end"], how="left"
    ).with_columns(
        pl.col("n_mania_rating").fill_null(0), pl.col("has_mania_rating").fill_null(False)
    )


def inpatient_b_pipeline() -> pl.LazyFrame:
    adm = load_admissions()
    dx_b = load_bipolar_b_diagnoses()
    mania = load_mas()
    global_min = get_global_min_mania_timestamp()

    dx_b_patients = dx_b.select("dw_ek_borger").unique()

    adm_f2b = (
        adm.join(dx_b_patients, on="dw_ek_borger", how="inner")
        .filter(pl.col("timestamp_start") >= pl.lit(global_min))
        .with_columns(
            (
                pl.col("dw_ek_borger").cast(pl.Utf8)
                + "_"
                + pl.col("timestamp_start").dt.strftime("%Y%m%d%H%M%S")
            ).alias("admission_id")
        )
        .unique(subset=["dw_ek_borger", "admission_id", "timestamp_start", "timestamp_end"])
    )

    joined = (
        adm_f2b.join(mania, on="dw_ek_borger", how="left")
        .filter(
            (pl.col("mania_rating_timestamp") >= pl.col("timestamp_start"))
            & (pl.col("mania_rating_timestamp") <= pl.col("timestamp_end"))
        )
        .with_columns(pl.lit("inpatient").alias("contact_type"))
    )

    agg = (
        joined.group_by(["dw_ek_borger", "admission_id", "timestamp_start", "timestamp_end"])
        .agg(pl.col("mania_rating_timestamp").count().alias("n_mania_rating"))
        .with_columns((pl.col("n_mania_rating") > 0).alias("has_mania_rating"))
    )

    base = adm_f2b.with_columns(pl.lit("inpatient").alias("contact_type"))

    return base.join(
        agg, on=["dw_ek_borger", "admission_id", "timestamp_start", "timestamp_end"], how="left"
    ).with_columns(
        pl.col("n_mania_rating").fill_null(0), pl.col("has_mania_rating").fill_null(False)
    )


# --------------------------------------------------------------
# OUTPATIENT PIPELINES
# --------------------------------------------------------------


def outpatient_a_pipeline() -> pl.LazyFrame:
    op = load_outpatient()
    dx_a = load_bipolar_a_diagnoses()
    mania = load_mas()
    global_min = get_global_min_mania_timestamp()

    op_bipolar = (
        op.join(dx_a, on="dw_ek_borger", how="inner")
        .filter(pl.col("visit_timestamp") >= pl.lit(global_min))
        .unique(subset=["dw_ek_borger", "visit_timestamp"])
    )

    joined = (
        op_bipolar.join(mania, on="dw_ek_borger", how="left")
        .filter(pl.col("visit_timestamp").dt.date() == pl.col("mania_rating_timestamp").dt.date())
        .with_columns(pl.lit("outpatient").alias("contact_type"))
    )

    agg = (
        joined.group_by(["dw_ek_borger", "visit_timestamp"])
        .agg(pl.count("mania_rating_timestamp").alias("n_mania_rating"))
        .with_columns((pl.col("n_mania_rating") > 0).alias("has_mania_rating"))
    )

    base = op_bipolar.with_columns(pl.lit("outpatient").alias("contact_type"))

    return base.join(agg, on=["dw_ek_borger", "visit_timestamp"], how="left").with_columns(
        pl.col("n_mania_rating").fill_null(0), pl.col("has_mania_rating").fill_null(False)
    )


def outpatient_all_pipeline() -> pl.LazyFrame:
    op = load_outpatient()
    dx_all = load_bipolar_diagnoses()
    mania = load_mas()
    global_min = get_global_min_mania_timestamp()

    op_bipolar = (
        op.join(dx_all, on="dw_ek_borger", how="inner")
        .filter(pl.col("visit_timestamp") >= pl.lit(global_min))
        .unique(subset=["dw_ek_borger", "visit_timestamp"])
    )

    joined = (
        op_bipolar.join(mania, on="dw_ek_borger", how="left")
        .filter(pl.col("visit_timestamp").dt.date() == pl.col("mania_rating_timestamp").dt.date())
        .with_columns(pl.lit("outpatient").alias("contact_type"))
    )

    agg = (
        joined.group_by(["dw_ek_borger", "visit_timestamp"])
        .agg(pl.count("mania_rating_timestamp").alias("n_mania_rating"))
        .with_columns((pl.col("n_mania_rating") > 0).alias("has_mania_rating"))
    )

    base = op_bipolar.with_columns(pl.lit("outpatient").alias("contact_type"))

    return base.join(agg, on=["dw_ek_borger", "visit_timestamp"], how="left").with_columns(
        pl.col("n_mania_rating").fill_null(0), pl.col("has_mania_rating").fill_null(False)
    )


# --------------------------------------------------------------
# OVERVIEW
# --------------------------------------------------------------


def print_overview_tables(
    inpatient_a_df: pl.DataFrame,
    inpatient_b_df: pl.DataFrame,
    outpatient_df: pl.DataFrame,
    outpatient_all_df: pl.DataFrame,
) -> None:
    total_a = inpatient_a_df.height
    a_with = inpatient_a_df.filter(pl.col("has_mania_rating")).height
    pct_a = a_with / total_a * 100 if total_a > 0 else 0.0
    a_sum = inpatient_a_df["n_mania_rating"].sum()
    a_mean = (
        inpatient_a_df.filter(pl.col("n_mania_rating") > 0)["n_mania_rating"].mean()
        if inpatient_a_df.filter(pl.col("n_mania_rating") > 0).height > 0
        else 0.0
    )

    total_b = inpatient_b_df.height
    b_with = inpatient_b_df.filter(pl.col("has_mania_rating")).height
    pct_b = b_with / total_b * 100 if total_b > 0 else 0.0
    b_sum = inpatient_b_df["n_mania_rating"].sum()
    b_mean = (
        inpatient_b_df.filter(pl.col("n_mania_rating") > 0)["n_mania_rating"].mean()
        if inpatient_b_df.filter(pl.col("n_mania_rating") > 0).height > 0
        else 0.0
    )

    total_out = outpatient_df.height
    out_with = outpatient_df.filter(pl.col("has_mania_rating")).height
    pct_out = out_with / total_out * 100 if total_out > 0 else 0.0
    out_sum = outpatient_df["n_mania_rating"].sum()

    total_all = outpatient_all_df.height
    all_with = outpatient_all_df.filter(pl.col("has_mania_rating")).height
    pct_all = all_with / total_all * 100 if total_all > 0 else 0.0
    all_sum = outpatient_all_df["n_mania_rating"].sum()

    total_mania = pl.from_pandas(get_mania_rating_scores()).height

    overview = pl.DataFrame(
        {
            "Metric": [
                "Total inpatient A",
                "Inpatient A with mania",
                "Percent A with mania",
                "Mania A total",
                "Mean mania A",
                "Total inpatient B",
                "Inpatient B with mania",
                "Percent B with mania",
                "Mania B total",
                "Mean mania B",
                "Total outpatient (A)",
                "Outpatient A with mania",
                "Percent outpatient A",
                "Mania outpatient A",
                "Total outpatient (all)",
                "Outpatient all with mania",
                "Percent outpatient all",
                "Mania outpatient all",
                "Total mania scores",
            ],
            "Value": [
                str(total_a),
                str(a_with),
                f"{pct_a:.1f}%",
                str(int(a_sum)),
                f"{a_mean:.2f}",
                str(total_b),
                str(b_with),
                f"{pct_b:.1f}%",
                str(int(b_sum)),
                f"{b_mean:.2f}",
                str(total_out),
                str(out_with),
                f"{pct_out:.1f}%",
                str(int(out_sum)),
                str(total_all),
                str(all_with),
                f"{pct_all:.1f}%",
                str(int(all_sum)),
                str(total_mania),
            ],
        }
    )

    print("\n=== Mania rating utilisation overview ===")
    print(overview.to_pandas().to_string(index=False))


# --------------------------------------------------------------
# MAIN
# --------------------------------------------------------------

if __name__ == "__main__":
    inpatient_a_df = inpatient_a_pipeline().collect()
    inpatient_b_df = inpatient_b_pipeline().collect()
    outpatient_df = outpatient_a_pipeline().collect()
    outpatient_all_df = outpatient_all_pipeline().collect()

    print_overview_tables(inpatient_a_df, inpatient_b_df, outpatient_df, outpatient_all_df)
