from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels.formula.api as smf
from statsmodels.stats.outliers_influence import variance_inflation_factor

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "raw" / "student-mat.csv"
REPORT_DIR = ROOT / "reports"
VISUAL_DIR = ROOT / "visuals"

REPORT_DIR.mkdir(parents=True, exist_ok=True)
VISUAL_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid")


def calculate_vif(model):
    design_matrix = model.model.exog
    names = model.model.exog_names

    results = []

    for index, name in enumerate(names):
        if name == "Intercept":
            continue

        results.append({
            "variable": name,
            "VIF": variance_inflation_factor(
                design_matrix, index
            )
        })

    return pd.DataFrame(results).sort_values(
        "VIF", ascending=False
    )


def save_model_results(model, model_name):
    coefficients = pd.DataFrame({
        "variable": model.params.index,
        "coefficient": model.params.values,
        "robust_standard_error": model.bse.values,
        "t_statistic": model.tvalues.values,
        "p_value": model.pvalues.values
    })

    confidence_intervals = model.conf_int()
    coefficients["ci_lower"] = confidence_intervals[0].values
    coefficients["ci_upper"] = confidence_intervals[1].values

    coefficients["significant_at_5_percent"] = (
        coefficients["p_value"] < 0.05
    )

    coefficients.to_csv(
        REPORT_DIR / f"{model_name}_coefficients.csv",
        index=False
    )

    return coefficients


def run_regression_analysis():
    data = pd.read_csv(DATA_PATH, sep=";")

    model_1_formula = (
        "G3 ~ age + C(sex) + C(address) + Medu + Fedu "
        "+ studytime + failures + absences + goout "
        "+ Dalc + Walc + traveltime"
    )

    model_2_formula = (
        model_1_formula + " + G1 + G2"
    )

    model_1 = smf.ols(
        model_1_formula,
        data=data
    ).fit(cov_type="HC3")

    model_2 = smf.ols(
        model_2_formula,
        data=data
    ).fit(cov_type="HC3")

    model_summary = pd.DataFrame([
        {
            "model": "Model 1: Background and behavioural factors",
            "observations": int(model_1.nobs),
            "R_squared": model_1.rsquared,
            "adjusted_R_squared": model_1.rsquared_adj,
            "RMSE": np.sqrt(np.mean(model_1.resid ** 2)),
            "AIC": model_1.aic,
            "BIC": model_1.bic
        },
        {
            "model": "Model 2: Including previous grades",
            "observations": int(model_2.nobs),
            "R_squared": model_2.rsquared,
            "adjusted_R_squared": model_2.rsquared_adj,
            "RMSE": np.sqrt(np.mean(model_2.resid ** 2)),
            "AIC": model_2.aic,
            "BIC": model_2.bic
        }
    ])

    model_summary.to_csv(
        REPORT_DIR / "regression_model_comparison.csv",
        index=False
    )

    coefficients_1 = save_model_results(
        model_1, "regression_model_1"
    )

    coefficients_2 = save_model_results(
        model_2, "regression_model_2"
    )

    vif_results = calculate_vif(model_2)
    vif_results.to_csv(
        REPORT_DIR / "regression_vif.csv",
        index=False
    )

    residual_data = pd.DataFrame({
        "predicted": model_2.fittedvalues,
        "residuals": model_2.resid
    })

    fig, ax = plt.subplots(figsize=(10, 6))

    sns.scatterplot(
        data=residual_data,
        x="predicted",
        y="residuals",
        alpha=0.65,
        ax=ax
    )

    ax.axhline(0, linestyle="--")
    ax.set_title("Regression Residuals vs Predicted Values")
    ax.set_xlabel("Predicted Final Grade")
    ax.set_ylabel("Residuals")

    fig.tight_layout()
    fig.savefig(
        VISUAL_DIR / "regression_residuals.png",
        dpi=300
    )
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 6))

    sns.histplot(
        model_2.resid,
        kde=True,
        ax=ax
    )

    ax.set_title("Distribution of Regression Residuals")
    ax.set_xlabel("Residuals")

    fig.tight_layout()
    fig.savefig(
        VISUAL_DIR / "regression_residual_distribution.png",
        dpi=300
    )
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 6))

    import statsmodels.api as sm

    sm.qqplot(
        model_2.resid,
        line="45",
        fit=True,
        ax=ax
    )

    ax.set_title("Normal Q-Q Plot of Regression Residuals")

    fig.tight_layout()
    fig.savefig(
        VISUAL_DIR / "regression_qq_plot.png",
        dpi=300
    )
    plt.close(fig)

    print("\nREGRESSION ANALYSIS COMPLETE")

    print("\nMODEL COMPARISON")
    print(model_summary.round(4).to_string(index=False))

    print("\nMODEL 1 COEFFICIENTS")
    print(coefficients_1.round(4).to_string(index=False))

    print("\nMODEL 2 COEFFICIENTS")
    print(coefficients_2.round(4).to_string(index=False))

    print("\nMODEL 2 MULTICOLLINEARITY CHECK")
    print(vif_results.round(3).to_string(index=False))

    print("\nMODEL 2 RESIDUAL DIAGNOSTICS")
    print("Residual mean:", round(model_2.resid.mean(), 4))
    print("Residual standard deviation:", round(model_2.resid.std(), 4))

    print("\nVISUALIZATIONS SAVED TO:", VISUAL_DIR)
    print("REPORTS SAVED TO:", REPORT_DIR)


if __name__ == "__main__":
    run_regression_analysis()
