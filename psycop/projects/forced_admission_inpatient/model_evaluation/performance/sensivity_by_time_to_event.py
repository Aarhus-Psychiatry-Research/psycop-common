from collections.abc import Sequence

import pandas as pd
import plotnine as pn
import polars as pl

from psycop.common.model_evaluation.binary.time.timedelta_data import (
    get_sensitivity_by_timedelta_df,
)
from psycop.common.model_training.training_output.dataclasses import (
    get_predictions_for_positive_rate,
)
from psycop.projects.forced_admission_inpatient.model_eval.config import FA_PN_THEME
from psycop.projects.forced_admission_inpatient.model_evaluation.utils import (
    expand_eval_df_with_extra_cols,
)


class SensitivityByTimeToEventPlot:
    def __init__(
        self,
        eval_df: pl.DataFrame,
        flattened_df_path: str,
        outcome_timestamp_col_name: str,
        positive_rates: Sequence[float] | None = None,
        pred_timestamp_col: str = "timestamp",
        outcome_col: str | None = None,
    ) -> None:
        # Returns a pandas frame with parsed prediction time, patient id, age and outcome timestamps
        self.eval_df: pd.DataFrame = expand_eval_df_with_extra_cols(
            eval_df=eval_df,
            flattened_df_path=flattened_df_path,
            outcome_timestamp_col_name=outcome_timestamp_col_name,
        )
        self.positive_rates = positive_rates or [0.01, 0.03, 0.05, 0.075, 0.1, 0.2]
        self.pred_timestamp_col = pred_timestamp_col
        # parse_outcome_timestamps names the outcome column "timestamp_outcome"
        self.outcome_col = outcome_col or "timestamp_outcome"

    def _get_data(self) -> pd.DataFrame:
        df = self.eval_df

        dfs = []
        for ppr in self.positive_rates:
            y_hat_int, actual_positive_rate = get_predictions_for_positive_rate(
                desired_positive_rate=ppr, y_hat_probs=df["y_hat_prob"]
            )

            sens_df = get_sensitivity_by_timedelta_df(
                y=df["y"],
                y_hat=y_hat_int,
                time_one=df[self.pred_timestamp_col],
                time_two=df[self.outcome_col],
                direction="t2-t1",
                bins=range(0, 180, 30),
                bin_unit="D",
                bin_continuous_input=True,
                drop_na_events=True,
            )
            # Convert to string to allow distinct scales for color
            sens_df["actual_positive_rate"] = f"{actual_positive_rate:.3f}"
            dfs.append(sens_df)

        plot_df = pd.concat(dfs)
        categories = plot_df["unit_from_event_binned"].dtype.categories  # type: ignore
        plot_df["unit_from_event_binned"] = plot_df["unit_from_event_binned"].cat.set_categories(
            new_categories=categories,
            ordered=True,  # type: ignore
        )
        return plot_df

    def __call__(self) -> pn.ggplot:
        df = self._get_data()

        p = (
            pn.ggplot(
                df,
                pn.aes(
                    x="unit_from_event_binned",
                    y="sensitivity",
                    ymin="ci_lower",
                    ymax="ci_upper",
                    color="actual_positive_rate",
                ),
            )
            + pn.scale_x_discrete()
            + pn.geom_point()
            + pn.geom_linerange(size=0.5)
            + pn.labs(x="Days to outcome", y="Sensitivity", color="Predicted Positive Rate")
            + FA_PN_THEME
            + pn.scale_color_brewer(type="qual", palette=2)
            + pn.theme(
                axis_text_x=pn.element_text(rotation=45, hjust=1),
                panel_grid_major=pn.element_blank(),
                panel_grid_minor=pn.element_blank(),
                legend_text=pn.element_text(size=10, color="black"),
                legend_position=(0.90, 0.12),
                axis_text=pn.element_text(size=10, weight="bold", color="black"),
                axis_title=pn.element_text(size=14, color="black"),
            )
        )

        for value in df["actual_positive_rate"].unique():
            p += pn.geom_path(df[df["actual_positive_rate"] == value], group=1)  # type: ignore
        return p
