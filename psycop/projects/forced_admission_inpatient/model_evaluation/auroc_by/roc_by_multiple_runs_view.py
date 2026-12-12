from dataclasses import dataclass

import plotnine as pn
import polars as pl

from psycop.projects.forced_admission_outpatient.model_evaluation.auroc_by.roc_by_multiple_runs_model import (
    ROCByGroupDF,
)
from psycop.projects.forced_admission_outpatient.model_evaluation.single_run_artifact import (
    SingleRunPlot,
)


@dataclass(frozen=True)
class ROCByGroupPlot(SingleRunPlot):
    data: ROCByGroupDF

    def __call__(self) -> pn.ggplot:
        abline_df = pl.DataFrame({"fpr": [0, 1], "tpr": [0, 1]})

        df = self.data.with_columns(
            pl.col("AUROC")
            .map_elements(lambda auroc: f"AUROC: {auroc:.2f}", return_dtype=pl.String)
            .alias("run_name")
        )
        order = (
            df.group_by("run_name")
            .agg(pl.col("AUROC").max())
            .sort(by="AUROC", descending=True)
            .get_column("run_name")
            .to_list()
        )
        df = df.with_columns(pl.col("run_name").cast(pl.Enum(order)))

        return (
            pn.ggplot(df, pn.aes(x="fpr", y="tpr", color="run_name"))
            + pn.geom_line(size=1)
            + pn.geom_abline(intercept=0, slope=1, linetype="dotted", color="black")
            + pn.scale_color_manual(values=["black"])
            + pn.scale_x_continuous(
                breaks=[0, 0.25, 0.5, 0.75, 1], labels=["0", "0.25", "0.50", "0.75", "1"]
            )
            + pn.scale_y_continuous(
                breaks=[0, 0.25, 0.5, 0.75, 1], labels=["0", ".25", ".50", ".75", "1"]
            )
            + pn.labs(
                title="Receiver Operating Characteristic (ROC) Curve",
                x="1 - Specificity",
                y="Sensitivity",
            )
            + pn.coord_cartesian(xlim=(0, 1), ylim=(0, 1))
            + pn.theme_gray()
            + pn.theme(
                plot_title=pn.element_text(size=14, ha="left"),
                legend_position=(0.82, 0.15),
                legend_direction="vertical",
                legend_title=pn.element_blank(),
                legend_key=pn.element_blank(),
                legend_background=pn.element_blank(),
                axis_title=pn.element_text(size=14),
                legend_text=pn.element_text(size=11),
                axis_text=pn.element_text(size=10, weight="bold", color="black"),
                figure_size=(5, 5),
            )
        )
