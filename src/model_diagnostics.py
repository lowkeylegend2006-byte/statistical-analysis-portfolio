from pathlib import Path

import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.stats.diagnostic import (
    het_breuschpagan,
    linear_reset
)
from statsmodels.stats.stattools import jarque_bera

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "raw" / "student-mat.csv"
REPORT_DIR = ROOT / "reports"

REPORT_DIR.mkdir(parents=True, exist_ok=True)


def run_model_diagnostics():
    data = pd.read_csv(DATA_PATH, sep=";")

    formula = (
        "G3 ~ age + C(sex) + C(address) + Medu + Fedu "
        "+ studytime + failures + absences + goout "
        "+ Dalc + Walc + traveltime + G1 + G2"
    )

    model = smf.ols(formula, data=data).fit(cov_type="HC3")

    residuals = model.resid
    fitted = model.fittedvalues

    bp_result = het_breuschpagan(
        residuals,
        model.model.exog
    )

    jb_stat, jb_pvalue, skewness, kurtosis = jarque_bera(
        residuals
    )

    reset_result = linear_reset(
        model,
        power=2,
        test_type="fitted",
        use_f=True
    )

    influence = model.get_influence()
    cooks_distance = influence.cooks_distance[0]
    leverage = influence.hat_matrix_diag

    influential_threshold = 4 / len(data)

    diagnostics = [
        {
            "diagnostic": "Breusch-Pagan heteroskedasticity test",
            "statistic": bp_result[0],
            "p_value": bp_result[1],
            "interpretation": (
                "Evidence of heteroskedasticity"
                if bp_result[1] < 0.05
                else "No significant evidence of heteroskedasticity"
            )
        },
        {
            "diagnostic": "Jarque-Bera residual normality test",
            "statistic": jb_stat,
            "p_value": jb_pvalue,
            "interpretation": (
                "Residuals depart from normality"
                if jb_pvalue < 0.05
                else "No significant evidence against normality"
            )
        },
        {
            "diagnostic": "Ramsey RESET specification test",
            "statistic": float(reset_result.fvalue),
            "p_value": float(reset_result.pvalue),
            "interpretation": (
                "Possible model specification problem"
                if reset_result.pvalue < 0.05
                else "No significant evidence of specification problems"
            )
        }
    ]

    diagnostics_df = pd.DataFrame(diagnostics)

    diagnostics_df.to_csv(
        REPORT_DIR / "regression_diagnostics.csv",
        index=False
    )

    influence_df = pd.DataFrame({
        "row_index": data.index,
        "final_grade": data["G3"],
        "predicted_grade": fitted,
        "residual": residuals,
        "cooks_distance": cooks_distance,
        "leverage": leverage,
        "potentially_influential": (
            cooks_distance > influential_threshold
        )
    })

    influence_df.to_csv(
        REPORT_DIR / "regression_influence_analysis.csv",
        index=False
    )

    print("\nMODEL DIAGNOSTICS COMPLETE")

    print("\nSTATISTICAL DIAGNOSTIC TESTS")
    print(diagnostics_df.round(5).to_string(index=False))

    print("\nINFLUENCE ANALYSIS")
    print("Cook's distance threshold:", round(influential_threshold, 5))
    print(
        "Potentially influential observations:",
        int(influence_df["potentially_influential"].sum())
    )

    print("Maximum Cook's distance:", round(cooks_distance.max(), 5))
    print("Maximum leverage:", round(leverage.max(), 5))
    print("Condition number:", round(model.condition_number, 3))

    print("\nREPORTS SAVED TO:", REPORT_DIR)


if __name__ == "__main__":
    run_model_diagnostics()
