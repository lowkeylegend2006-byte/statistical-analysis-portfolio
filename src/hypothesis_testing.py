from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.oneway import anova_oneway
from statsmodels.stats.multitest import multipletests

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "raw" / "student-mat.csv"
REPORT_DIR = ROOT / "reports"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

ALPHA = 0.05


def run_hypothesis_testing():
    data = pd.read_csv(DATA_PATH, sep=";")

    results = []

    study_groups = [
        group["G3"].to_numpy()
        for _, group in data.groupby("studytime")
    ]

    study_anova = anova_oneway(
        data["G3"].to_numpy(),
        data["studytime"].to_numpy(),
        use_var="unequal",
        welch_correction=True
    )

    results.append({
        "test": "Welch ANOVA: Study time and final grade",
        "null_hypothesis": "Mean final grades are equal across study-time groups",
        "test_statistic": float(study_anova.statistic),
        "degrees_of_freedom": str(study_anova.df),
        "p_value": float(study_anova.pvalue)
    })

    female = data.loc[data["sex"] == "F", "G3"].to_numpy()
    male = data.loc[data["sex"] == "M", "G3"].to_numpy()

    t_result = stats.ttest_ind(
        female,
        male,
        equal_var=False,
        alternative="two-sided"
    )

    female_mean = female.mean()
    male_mean = male.mean()
    mean_difference = female_mean - male_mean

    female_var = female.var(ddof=1)
    male_var = male.var(ddof=1)

    standard_error = np.sqrt(
        female_var / len(female) + male_var / len(male)
    )

    degrees_freedom = (
        (female_var / len(female) + male_var / len(male)) ** 2
        /
        (
            (female_var / len(female)) ** 2 / (len(female) - 1)
            +
            (male_var / len(male)) ** 2 / (len(male) - 1)
        )
    )

    critical_value = stats.t.ppf(
        1 - ALPHA / 2,
        degrees_freedom
    )

    ci_lower = mean_difference - critical_value * standard_error
    ci_upper = mean_difference + critical_value * standard_error

    results.append({
        "test": "Welch t-test: Female versus male final grades",
        "null_hypothesis": "Female and male population mean grades are equal",
        "test_statistic": float(t_result.statistic),
        "degrees_of_freedom": float(degrees_freedom),
        "p_value": float(t_result.pvalue)
    })

    results_df = pd.DataFrame(results)

    results_df["holm_adjusted_p_value"] = multipletests(
        results_df["p_value"],
        method="holm"
    )[1]

    results_df["significant_at_5_percent"] = (
        results_df["holm_adjusted_p_value"] < ALPHA
    )

    results_df["interpretation"] = results_df[
        "significant_at_5_percent"
    ].map({
        True: "Reject the null hypothesis",
        False: "Fail to reject the null hypothesis"
    })

    results_df.to_csv(
        REPORT_DIR / "hypothesis_test_results.csv",
        index=False
    )

    study_summary = (
        data.groupby("studytime")
        .agg(
            students=("G3", "size"),
            mean_grade=("G3", "mean"),
            standard_deviation=("G3", "std")
        )
        .reset_index()
    )

    study_summary.to_csv(
        REPORT_DIR / "studytime_group_statistics.csv",
        index=False
    )

    gender_summary = (
        data.groupby("sex")
        .agg(
            students=("G3", "size"),
            mean_grade=("G3", "mean"),
            standard_deviation=("G3", "std")
        )
        .reset_index()
    )

    gender_summary.to_csv(
        REPORT_DIR / "gender_group_statistics.csv",
        index=False
    )

    confidence_interval = pd.DataFrame([{
        "comparison": "Female minus male",
        "mean_difference": mean_difference,
        "confidence_level": 0.95,
        "confidence_interval_lower": ci_lower,
        "confidence_interval_upper": ci_upper
    }])

    confidence_interval.to_csv(
        REPORT_DIR / "gender_mean_difference_confidence_interval.csv",
        index=False
    )

    print("\nHYPOTHESIS TESTING COMPLETE")

    print("\nHYPOTHESIS TEST RESULTS")
    print(
        results_df[
            [
                "test",
                "test_statistic",
                "degrees_of_freedom",
                "p_value",
                "holm_adjusted_p_value",
                "significant_at_5_percent",
                "interpretation"
            ]
        ].round(5).to_string(index=False)
    )

    print("\nSTUDY TIME GROUP STATISTICS")
    print(study_summary.round(3).to_string(index=False))

    print("\nGENDER GROUP STATISTICS")
    print(gender_summary.round(3).to_string(index=False))

    print("\nFEMALE MINUS MALE MEAN DIFFERENCE")
    print(f"{mean_difference:.3f}")

    print(
        "95% CONFIDENCE INTERVAL: "
        f"[{ci_lower:.3f}, {ci_upper:.3f}]"
    )

    print("\nREPORTS SAVED TO:", REPORT_DIR)


if __name__ == "__main__":
    run_hypothesis_testing()
