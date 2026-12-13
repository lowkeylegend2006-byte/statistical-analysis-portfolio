from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "raw" / "student-mat.csv"
REPORT_DIR = ROOT / "reports"
PROCESSED_DIR = ROOT / "data" / "processed"

REPORT_DIR.mkdir(parents=True, exist_ok=True)
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


def run_data_quality_analysis():
    data = pd.read_csv(DATA_PATH, sep=";")

    numerical = data.select_dtypes(include="number")
    categorical = data.select_dtypes(exclude="number")

    quality = {
        "observations": len(data),
        "variables": len(data.columns),
        "missing_values": int(data.isnull().sum().sum()),
        "duplicate_rows": int(data.duplicated().sum()),
        "duplicate_columns": int(data.columns.duplicated().sum()),
        "numerical_variables": len(numerical.columns),
        "categorical_variables": len(categorical.columns),
        "final_grade_minimum": int(data["G3"].min()),
        "final_grade_maximum": int(data["G3"].max()),
        "final_grade_mean": round(data["G3"].mean(), 2),
        "final_grade_median": round(data["G3"].median(), 2),
        "final_grade_standard_deviation": round(data["G3"].std(), 2),
    }

    quality_report = pd.Series(quality, name="value")
    quality_report.to_csv(REPORT_DIR / "data_quality_report.csv")

    data.dtypes.astype(str).rename("data_type").to_csv(
        REPORT_DIR / "variable_types.csv"
    )

    numerical.describe().T.to_csv(
        REPORT_DIR / "descriptive_statistics.csv"
    )

    categorical_summary = []

    for column in categorical.columns:
        counts = data[column].value_counts(dropna=False)

        for category, count in counts.items():
            categorical_summary.append({
                "variable": column,
                "category": category,
                "frequency": count,
                "percentage": round(count / len(data) * 100, 2)
            })

    pd.DataFrame(categorical_summary).to_csv(
        REPORT_DIR / "categorical_summary.csv",
        index=False
    )

    grade_distribution = (
        data["G3"]
        .value_counts()
        .sort_index()
        .rename_axis("final_grade")
        .reset_index(name="frequency")
    )

    grade_distribution["percentage"] = (
        grade_distribution["frequency"] / len(data) * 100
    ).round(2)

    grade_distribution.to_csv(
        REPORT_DIR / "final_grade_distribution.csv",
        index=False
    )

    print("\nDATA QUALITY ANALYSIS COMPLETE")
    print("\nDATA QUALITY SUMMARY")
    print(quality_report.to_string())
    print("\nNUMERICAL DESCRIPTIVE STATISTICS")
    print(numerical.describe().round(2).to_string())
    print("\nFINAL GRADE DISTRIBUTION")
    print(grade_distribution.to_string(index=False))
    print("\nREPORTS SAVED TO:", REPORT_DIR)


if __name__ == "__main__":
    run_data_quality_analysis()
