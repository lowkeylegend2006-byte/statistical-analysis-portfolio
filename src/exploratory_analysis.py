from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "raw" / "student-mat.csv"
VISUAL_DIR = ROOT / "visuals"
REPORT_DIR = ROOT / "reports"

VISUAL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid", context="notebook")


def run_exploratory_analysis():
    data = pd.read_csv(DATA_PATH, sep=";")

    study_labels = {
        1: "Less than 2 hours",
        2: "2 to 5 hours",
        3: "5 to 10 hours",
        4: "More than 10 hours"
    }

    data["studytime_label"] = data["studytime"].map(study_labels)

    study_summary = (
        data.groupby("studytime", observed=True)
        .agg(
            students=("G3", "size"),
            mean_final_grade=("G3", "mean"),
            median_final_grade=("G3", "median"),
            grade_std=("G3", "std")
        )
        .reset_index()
    )

    study_summary["studytime_label"] = (
        study_summary["studytime"].map(study_labels)
    )

    study_summary = study_summary.round(2)

    study_summary.to_csv(
        REPORT_DIR / "studytime_performance.csv",
        index=False
    )

    correlation = data.select_dtypes(include="number").corr()

    correlation["G3"].sort_values(
        ascending=False
    ).rename("correlation_with_G3").to_csv(
        REPORT_DIR / "grade_correlations.csv"
    )

    fig, ax = plt.subplots(figsize=(10, 6))

    sns.histplot(
        data=data,
        x="G3",
        bins=21,
        discrete=True,
        kde=True,
        ax=ax
    )

    ax.set_title("Distribution of Final Mathematics Grades")
    ax.set_xlabel("Final Grade (G3)")
    ax.set_ylabel("Number of Students")

    fig.tight_layout()
    fig.savefig(VISUAL_DIR / "final_grade_distribution.png", dpi=300)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 6))

    sns.boxplot(
        data=data,
        x="studytime_label",
        y="G3",
        order=list(study_labels.values()),
        ax=ax
    )

    ax.set_title("Final Grades by Weekly Study Time")
    ax.set_xlabel("Weekly Study Time")
    ax.set_ylabel("Final Grade (G3)")
    ax.tick_params(axis="x", rotation=15)

    fig.tight_layout()
    fig.savefig(VISUAL_DIR / "grades_by_studytime.png", dpi=300)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 6))

    sns.regplot(
        data=data,
        x="G1",
        y="G3",
        scatter_kws={"alpha": 0.55},
        line_kws={"color": "red"},
        ax=ax
    )

    ax.set_title("Relationship Between First Period and Final Grades")
    ax.set_xlabel("First Period Grade (G1)")
    ax.set_ylabel("Final Grade (G3)")

    fig.tight_layout()
    fig.savefig(VISUAL_DIR / "first_period_vs_final_grade.png", dpi=300)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(13, 10))

    sns.heatmap(
        correlation,
        cmap="coolwarm",
        center=0,
        annot=True,
        fmt=".2f",
        square=True,
        linewidths=0.4,
        ax=ax
    )

    ax.set_title("Correlation Matrix of Numerical Variables")

    fig.tight_layout()
    fig.savefig(VISUAL_DIR / "correlation_heatmap.png", dpi=300)
    plt.close(fig)

    print("\nEXPLORATORY DATA ANALYSIS COMPLETE")

    print("\nFINAL GRADES BY STUDY TIME")
    print(study_summary.to_string(index=False))

    print("\nSTRONGEST CORRELATIONS WITH FINAL GRADE")
    print(
        correlation["G3"]
        .sort_values(ascending=False)
        .round(3)
        .to_string()
    )

    print("\nVISUALIZATIONS SAVED TO:", VISUAL_DIR)
    print("STATISTICAL SUMMARIES SAVED TO:", REPORT_DIR)


if __name__ == "__main__":
    run_exploratory_analysis()
