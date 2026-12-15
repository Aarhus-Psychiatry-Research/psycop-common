from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import polars as pl

from psycop.projects.restraint.evaluation.utils import read_eval_df_from_disk


def decision_curve_analysis(eval_df: pl.DataFrame) -> dict:  # type: ignore
    # Calculate calibration curve
    y_true = np.array(eval_df["y"])
    y_prob = np.array(eval_df["y_hat_prob"])

    # Define thresholds excluding 0 and 1 to avoid division by zero
    thresholds = np.linspace(0.01, 0.99, 100)

    # Number of samples
    n = len(y_true)

    # Prevalence of positive class
    treat_all = y_true.mean()

    # Net benefits for different strategies
    net_benefit_model = []
    net_benefit_all = []
    net_benefit_none = [0] * len(thresholds)  # Net benefit for treating none is always 0

    # Iterate over thresholds to calculate net benefits
    for threshold in thresholds:
        # Predicted positive based on threshold
        y_pred = (y_prob >= threshold).astype(int)

        # True Positives and False Positives
        tp = np.sum((y_true == 1) & (y_pred == 1))
        fp = np.sum((y_true == 0) & (y_pred == 1))

        # Net benefit calculation for the model
        nb_model = (tp / n) - (fp / n) * (threshold / (1 - threshold))
        nb_all = treat_all - (1 - treat_all) * (threshold / (1 - threshold))

        # Append net benefits
        net_benefit_model.append(nb_model)
        net_benefit_all.append(nb_all)

    # Package dca in a dictionary
    dca = {
        "thresholds": thresholds,
        "net_benefit_model": net_benefit_model,
        "net_benefit_all": net_benefit_all,
        "net_benefit_none": net_benefit_none,
    }

    return dca


def plot_decision_curve_multiple_models(dcas: dict[str, dict], save_dir: Path):  # type: ignore
    plt.figure(figsize=(8, 6), dpi=300)

    # Treat all / none drawn once (assumes both models use the same test set)
    first_dca = next(iter(dcas.values()))

    plt.plot(
        first_dca["thresholds"],
        first_dca["net_benefit_all"],
        label="Treat All",
        linestyle="--",
        color="#009E73",
    )
    plt.plot(
        first_dca["thresholds"],
        first_dca["net_benefit_none"],
        label="Treat None",
        linestyle="--",
        color="gray",
    )

    # One line per model
    palette = plt.cm.get_cmap("tab10", len(dcas) + 1)
    for i, (model_name, dca) in enumerate(dcas.items(), 1):
        plt.plot(
            dca["thresholds"],
            dca["net_benefit_model"],
            label=model_name,
            color=palette(i),
            linewidth=1.5,
            alpha=0.9,
        )

    plt.xlabel("Threshold Probability")
    plt.ylabel("Net Benefit")
    plt.title("Decision Curve Analysis")
    plt.legend(loc="best")
    plt.grid(True)

    plt.xlim(0, 0.2)
    plt.ylim(-0.2, 0.15)

    save_dir.mkdir(parents=True, exist_ok=True)
    save_path_png = save_dir / "dca_all_models.png"

    plt.savefig(save_path_png, format="png", dpi=600, bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    base_path = "E:/shared_resources/forced_admissions_inpatient/eval_runs"
    experiments = {
        "Model 1": "inv_adm_all_features_v2",
        "Model 2": "inv_adm_log_reg_all_features_v2",
    }

    dcas = {}
    for label, experiment in experiments.items():
        experiment_path = f"{base_path}/{experiment}_best_run_evaluated_on_test"
        eval_df = read_eval_df_from_disk(experiment_path)
        eval_df = eval_df.with_columns(
            [pl.col("y").cast(pl.Int64), pl.col("y_hat_prob").cast(pl.Float64)]
        )
        dcas[label] = decision_curve_analysis(eval_df=eval_df)

    dca = decision_curve_analysis(eval_df=eval_df)

    save_dir = Path(base_path) / "figures_v2"
    plot_decision_curve_multiple_models(dcas=dcas, save_dir=save_dir)
