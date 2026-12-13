
from pathlib import Path
import re
from xml.sax.saxutils import escape

import pandas as pd

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import (
    BaseDocTemplate,
    Frame,
    Image,
    NextPageTemplate,
    PageBreak,
    PageBreakIfNotEmpty,
    PageTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
)

# ============================================================
# PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
VISUALS = ROOT / "visuals"

OUTPUT = REPORTS / "student_performance_statistical_analysis.pdf"

REPORTS.mkdir(parents=True, exist_ok=True)

# ============================================================
# DESIGN
# ============================================================

BROWN = colors.HexColor("#75502F")
DARK = colors.HexColor("#29251F")
BEIGE = colors.HexColor("#F5F1EA")
BORDER = colors.HexColor("#D8D0C5")
MUTED = colors.HexColor("#756B60")

PORTRAIT_SIZE = A4
LANDSCAPE_SIZE = landscape(A4)

styles = getSampleStyleSheet()

styles.add(ParagraphStyle(
    name="ReportTitleCustom",
    parent=styles["Title"],
    fontName="Helvetica-Bold",
    fontSize=25,
    leading=31,
    alignment=TA_CENTER,
    textColor=BROWN,
    spaceAfter=16,
))

styles.add(ParagraphStyle(
    name="SectionHeadingCustom",
    parent=styles["Heading2"],
    fontName="Helvetica-Bold",
    fontSize=14,
    leading=18,
    textColor=BROWN,
    spaceBefore=12,
    spaceAfter=8,
))

styles.add(ParagraphStyle(
    name="SubHeadingCustom",
    parent=styles["Heading3"],
    fontName="Helvetica-Bold",
    fontSize=10,
    leading=13,
    textColor=DARK,
    spaceBefore=8,
    spaceAfter=5,
))

styles.add(ParagraphStyle(
    name="BodyCustom",
    parent=styles["BodyText"],
    fontName="Helvetica",
    fontSize=9,
    leading=14,
    textColor=DARK,
    spaceAfter=8,
))

styles.add(ParagraphStyle(
    name="TableHeaderCustom",
    fontName="Helvetica-Bold",
    fontSize=6.5,
    leading=8,
    textColor=colors.white,
))

styles.add(ParagraphStyle(
    name="TableCellCustom",
    fontName="Helvetica",
    fontSize=6.5,
    leading=8,
    textColor=DARK,
))

styles.add(ParagraphStyle(
    name="CaptionCustom",
    fontName="Helvetica-Oblique",
    fontSize=7.5,
    leading=10,
    textColor=MUTED,
    spaceAfter=10,
))

# ============================================================
# STORY AND PAGE ORIENTATION
# ============================================================

story = []
current_template = "Portrait"


def switch_template(template_name):
    global current_template

    if template_name == current_template:
        return

    story.append(NextPageTemplate(template_name))
    story.append(PageBreak())

    current_template = template_name


def add_paragraph(content):
    switch_template("Portrait")
    story.append(Paragraph(content, styles["BodyCustom"]))


def add_heading(content, orientation="Portrait"):
    switch_template(orientation)
    story.append(
        Paragraph(content, styles["SectionHeadingCustom"])
    )


# ============================================================
# FORMATTING HELPERS
# ============================================================

def format_value(value):
    if pd.isna(value):
        return ""

    if isinstance(value, bool):
        return "Yes" if value else "No"

    if isinstance(value, (int, float)):
        if isinstance(value, float):
            return f"{value:.4f}"
        return str(value)

    value = str(value).strip()

    if value.lower() == "true":
        return "Yes"

    if value.lower() == "false":
        return "No"

    if re.fullmatch(r"0\.0+", value):
        return "<0.001"

    return value


def clean_dataframe(frame, filename):
    frame = frame.copy()

    # Standardize column names.
    frame.columns = [
        str(column).replace("_", " ").strip().title()
        for column in frame.columns
    ]

    # Remove unnamed CSV index columns.
    if len(frame.columns) > 0:
        first_column = frame.columns[0]

        if first_column.startswith("Unnamed"):
            if filename == "data_quality_report.csv":
                new_name = "Metric"
            elif filename == "grade_correlations.csv":
                new_name = "Predictor"
            else:
                new_name = "Record"

            frame.rename(
                columns={first_column: new_name},
                inplace=True,
            )

    rename_map = {
        "Correlation With G3": "Correlation",
        "Holm Adjusted P Value": "Holm Adjusted P",
        "P Value": "P Value",
        "Significant At 5 Percent": "Significant",
        "Robust Standard Error": "Robust SE",
        "Adjusted R Squared": "Adjusted R²",
        "R Squared": "R²",
        "Potentially Influential": "Flagged",
        "Degrees Of Freedom": "Degrees of Freedom",
        "Mean Final Grade": "Mean Grade",
        "Median Final Grade": "Median Grade",
        "Grade Std": "Grade SD",
        "Observations": "N",
        "Coefficient": "Estimate",
        "Test Statistic": "Statistic",
        "Cooks Distance": "Cook's D",
        "Studytime Label": "Study-Time Group",
    }

    frame.rename(columns=rename_map, inplace=True)

    # Format p-values.
    for column in ["P Value", "Holm Adjusted P"]:
        if column in frame.columns:
            frame[column] = frame[column].apply(
                lambda value: (
                    "<0.001"
                    if pd.notna(value)
                    and re.fullmatch(
                        r"0\.0+",
                        str(value).strip(),
                    )
                    else format_value(value)
                )
            )

    # Correct the verified degrees of freedom in the
    # hypothesis-testing results table.
    #
    # Welch ANOVA:
    # numerator df = 3
    # denominator df = 95.0192
    #
    # Welch t-test:
    # df = 390.569356

    if (
        filename == "hypothesis_test_results.csv"
        and "Degrees of Freedom" in frame.columns
    ):
        for index, row in frame.iterrows():
            test_name = str(row.iloc[0]).lower()

            if "welch anova" in test_name:
                frame.at[index, "Degrees of Freedom"] = "3, 95.02"

            elif "welch t-test" in test_name:
                frame.at[index, "Degrees of Freedom"] = "390.57"

    # Format remaining values.
    for column in frame.columns:
        if column in {
            "Metric",
            "Predictor",
            "Record",
            "Null Hypothesis",
            "Interpretation",
            "Degrees of Freedom",
        }:
            continue

        frame[column] = frame[column].apply(format_value)

    return frame


# ============================================================
# TABLE GENERATION
# ============================================================

def make_table(frame, available_width):
    if frame.empty or len(frame.columns) == 0:
        return None

    data = []

    rows = [frame.columns.tolist()] + frame.values.tolist()

    for row_number, row in enumerate(rows):
        formatted_row = []

        for value in row:
            cell_text = escape(str(value))

            if row_number == 0:
                formatted_row.append(
                    Paragraph(
                        cell_text,
                        styles["TableHeaderCustom"],
                    )
                )
            else:
                formatted_row.append(
                    Paragraph(
                        cell_text,
                        styles["TableCellCustom"],
                    )
                )

        data.append(formatted_row)

    column_count = len(frame.columns)
    weights = [1.0] * column_count

    special_weights = {
        "Interpretation": 2.5,
        "Null Hypothesis": 2.2,
        "Predictor": 1.4,
        "Diagnostic": 1.8,
        "Study-Time Group": 1.5,
    }

    for column, weight in special_weights.items():
        if column in frame.columns:
            weights[frame.columns.get_loc(column)] = weight

    total_weight = sum(weights)

    widths = [
        available_width * weight / total_weight
        for weight in weights
    ]

    table = Table(
        data,
        colWidths=widths,
        repeatRows=1,
        hAlign="LEFT",
    )

    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), BROWN),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.35, BORDER),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [
            colors.white,
            BEIGE,
        ]),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
    ]))

    return table


# ============================================================
# CSV TABLE LOADER
# ============================================================

def add_table_from_csv(
    filename,
    title,
    max_rows=None,
    filter_influential=False,
):
    path = REPORTS / filename

    if not path.exists():
        print(f"OPTIONAL REPORT NOT FOUND: {filename}")
        return

    frame = pd.read_csv(path)

    if frame.empty:
        return

    if (
        filter_influential
        and "potentially_influential" in frame.columns
    ):
        flags = (
            frame["potentially_influential"]
            .astype(str)
            .str.strip()
            .str.lower()
            .isin(["true", "1", "yes"])
        )

        frame = frame.loc[flags].copy()

        if "cooks_distance" in frame.columns:
            frame = frame.sort_values(
                "cooks_distance",
                ascending=False,
            )

        print(
            "INFLUENTIAL OBSERVATIONS INCLUDED: "
            f"{len(frame)}"
        )

    if max_rows is not None:
        frame = frame.head(max_rows)

    frame = clean_dataframe(frame, filename)

    use_landscape = len(frame.columns) >= 7

    if use_landscape:
        orientation = "Landscape"
        available_width = LANDSCAPE_SIZE[0] - 3.2 * cm
    else:
        orientation = "Portrait"
        available_width = PORTRAIT_SIZE[0] - 3.2 * cm

    add_heading(title, orientation=orientation)

    table = make_table(frame, available_width)

    if table is not None:
        story.append(table)
        story.append(Spacer(1, 10))


# ============================================================
# IMAGE GENERATION
# ============================================================

def add_image(filename, caption):
    path = VISUALS / filename

    if not path.exists():
        print(f"OPTIONAL VISUAL NOT FOUND: {filename}")
        return

    switch_template("Portrait")

    image = Image(str(path))
    image._restrictSize(16.5 * cm, 9.0 * cm)

    story.append(image)

    story.append(
        Paragraph(
            caption,
            styles["CaptionCustom"],
        )
    )

    story.append(Spacer(1, 8))


# ============================================================
# FOOTER
# ============================================================

def draw_footer(canvas, document):
    canvas.saveState()

    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(MUTED)

    page_width = document.pagesize[0]

    canvas.drawString(
        1.6 * cm,
        1.0 * cm,
        "Student Performance Statistical Analysis",
    )

    canvas.drawRightString(
        page_width - 1.6 * cm,
        1.0 * cm,
        f"Page {document.page}",
    )

    canvas.restoreState()


# ============================================================
# PAGE FRAMES
# ============================================================

portrait_frame = Frame(
    1.6 * cm,
    1.6 * cm,
    A4[0] - 3.2 * cm,
    A4[1] - 3.2 * cm,
    id="portrait_frame",
    leftPadding=0,
    rightPadding=0,
    topPadding=0,
    bottomPadding=0,
)

landscape_frame = Frame(
    1.6 * cm,
    1.6 * cm,
    LANDSCAPE_SIZE[0] - 3.2 * cm,
    LANDSCAPE_SIZE[1] - 3.2 * cm,
    id="landscape_frame",
    leftPadding=0,
    rightPadding=0,
    topPadding=0,
    bottomPadding=0,
)

document = BaseDocTemplate(
    str(OUTPUT),
    title="Student Performance Statistical Analysis",
    author="Independent Statistical Analysis Project",
)

document.addPageTemplates([
    PageTemplate(
        id="Portrait",
        frames=[portrait_frame],
        pagesize=PORTRAIT_SIZE,
        onPage=draw_footer,
    ),
    PageTemplate(
        id="Landscape",
        frames=[landscape_frame],
        pagesize=LANDSCAPE_SIZE,
        onPage=draw_footer,
    ),
])

# ============================================================
# COVER PAGE
# ============================================================

story.append(Spacer(1, 2.2 * cm))

story.append(
    Paragraph(
        "STUDENT PERFORMANCE<br/>STATISTICAL ANALYSIS",
        styles["ReportTitleCustom"],
    )
)

story.append(
    Paragraph(
        "An exploratory and inferential analysis of academic performance",
        styles["BodyCustom"],
    )
)

story.append(Spacer(1, 1.2 * cm))

add_paragraph(
    "<b>Project type:</b> Applied statistical analysis and regression modelling"
)

add_paragraph(
    "<b>Dataset:</b> UCI Student Performance Dataset — Mathematics records"
)

add_paragraph("<b>Observations:</b> 395 students")
add_paragraph("<b>Variables:</b> 33")

add_paragraph(
    "<b>Tools:</b> Python, pandas, NumPy, SciPy, statsmodels and Matplotlib"
)

add_paragraph(
    "<b>Prepared by:</b> Independent Statistical Analysis Project"
)

story.append(Spacer(1, 1.0 * cm))

add_paragraph(
    "This report examines student academic performance through data "
    "quality assessment, exploratory data analysis, hypothesis testing, "
    "regression modelling and model diagnostics."
)

# ============================================================
# 1. EXECUTIVE SUMMARY
# ============================================================

story.append(PageBreakIfNotEmpty())

add_heading("1. Executive Summary")

add_paragraph(
    "The analysis examined 395 Mathematics student records containing "
    "33 variables. The dataset had no missing values or duplicate records. "
    "The average final grade was 10.42 out of 20, with a standard deviation "
    "of 4.58."
)

add_paragraph(
    "Previous-period grades were strongly associated with final performance. "
    "The second-period grade had a correlation of approximately 0.905 with "
    "the final grade, while the first-period grade had a correlation of "
    "approximately 0.801."
)

add_paragraph(
    "The regression model incorporating previous grades achieved an "
    "R-squared of approximately 0.833. This represents in-sample explanatory "
    "power and should not be interpreted as validated predictive accuracy."
)

# ============================================================
# 2. DATA QUALITY
# ============================================================

add_heading("2. Data and Quality Assessment")

add_paragraph(
    "The Mathematics dataset contains 395 observations and 33 variables. "
    "The analysis identified zero missing values, zero duplicate rows and "
    "zero duplicate columns. The final grade variable (G3) ranges from 0 to 20."
)

add_paragraph(
    "A total of 38 students recorded a final grade of zero. These values "
    "were retained rather than automatically treated as missing observations. "
    "The maximum recorded absence count was 75."
)

add_table_from_csv(
    "data_quality_report.csv",
    "Data Quality Summary",
)

# ============================================================
# 3. EXPLORATORY DATA ANALYSIS
# ============================================================

add_heading("3. Exploratory Data Analysis")

add_paragraph(
    "Exploratory analysis examined grade distributions, relationships between "
    "academic and behavioural variables, and differences across study-time "
    "categories. Correlation measures describe association and do not "
    "establish causation."
)

add_image(
    "final_grade_distribution.png",
    "Figure 1. Distribution of final Mathematics grades.",
)

add_image(
    "grades_by_studytime.png",
    "Figure 2. Final grades across weekly study-time categories.",
)

add_image(
    "first_period_vs_final_grade.png",
    "Figure 3. Relationship between first-period and final grades.",
)

add_image(
    "correlation_heatmap.png",
    "Figure 4. Correlation structure among numerical variables.",
)

add_table_from_csv(
    "grade_correlations.csv",
    "Correlations with Final Grade",
)

add_table_from_csv(
    "studytime_performance.csv",
    "Final Grade by Study-Time Category",
)

# ============================================================
# 4. HYPOTHESIS TESTING
# ============================================================

story.append(PageBreakIfNotEmpty())

add_heading("4. Hypothesis Testing")

add_paragraph(
    "Welch's ANOVA was used to examine whether mean final grades differed "
    "across study-time categories. A Welch two-sample t-test examined "
    "differences between female and male students. Holm adjustment was "
    "applied to account for the two hypothesis tests."
)

add_paragraph(
    "Study time: The Welch ANOVA produced F = 1.592 and p = 0.196. "
    "There was insufficient evidence to reject the null hypothesis of equal "
    "mean grades across study-time groups at the 5% significance level."
)

add_paragraph(
    "Gender: The unadjusted test produced p = 0.0396, but the "
    "Holm-adjusted p-value was 0.0792. Therefore, the result was not "
    "statistically significant at the 5% level after adjustment."
)

add_table_from_csv(
    "hypothesis_test_results.csv",
    "Hypothesis Test Results",
)

# ============================================================
# 5. REGRESSION ANALYSIS
# ============================================================

add_heading("5. Regression Analysis")

add_paragraph(
    "Two ordinary least squares regression models were estimated. "
    "HC3 heteroskedasticity-robust standard errors were used for "
    "coefficient inference."
)

add_paragraph(
    "Model 1 included demographic, family, academic-history and behavioural "
    "predictors, excluding G1 and G2. The model achieved R-squared = 0.1923."
)

add_paragraph(
    "Model 2 added first-period and second-period grades. The model achieved "
    "R-squared = 0.8325 and adjusted R-squared = 0.8264."
)

add_paragraph(
    "The second-period grade was strongly positively associated with final "
    "grade, with an estimated coefficient of approximately 0.963. The "
    "first-period grade coefficient was approximately 0.169. These are "
    "conditional associations, not causal effects."
)

add_paragraph(
    "The positive conditional coefficient for absences in Model 2 should "
    "not be interpreted as evidence that absenteeism improves academic "
    "performance. Coefficients depend on the other included predictors "
    "and the model specification."
)

add_table_from_csv(
    "regression_model_comparison.csv",
    "Regression Model Comparison",
)

add_table_from_csv(
    "regression_model_1_coefficients.csv",
    "Model 1 Coefficients",
)

add_table_from_csv(
    "regression_model_2_coefficients.csv",
    "Model 2 Coefficients",
)

add_image(
    "regression_residuals.png",
    "Figure 5. Regression residuals against predicted values.",
)

add_image(
    "regression_residual_distribution.png",
    "Figure 6. Distribution of regression residuals.",
)

add_image(
    "regression_qq_plot.png",
    "Figure 7. Normal Q-Q plot of regression residuals.",
)

# ============================================================
# 6. MODEL DIAGNOSTICS
# ============================================================

story.append(PageBreakIfNotEmpty())

add_heading("6. Model Diagnostics")

add_paragraph(
    "The Breusch-Pagan test indicated heteroskedasticity "
    "(statistic = 51.148, p less than 0.001). HC3 robust standard errors "
    "were therefore used for regression coefficient inference."
)

add_paragraph(
    "The Jarque-Bera test indicated that residuals departed from normality "
    "(statistic = 1130.779, p less than 0.001). Residual non-normality does "
    "not by itself invalidate OLS estimates, although it is relevant when "
    "assessing finite-sample inference."
)

add_paragraph(
    "The Ramsey RESET test was not statistically significant "
    "(statistic = 0.413, p = 0.521), providing no significant evidence of "
    "functional-form specification problems under this test."
)

add_paragraph(
    "Thirty observations exceeded the Cook's distance screening threshold "
    "of 4/n. The maximum Cook's distance was 0.0696 and maximum leverage "
    "was 0.2231. These observations warrant review but were not automatically "
    "removed. The condition number was 387.08; interpretation requires "
    "caution because it can be affected by predictor scaling."
)

add_table_from_csv(
    "regression_diagnostics.csv",
    "Statistical Diagnostic Tests",
)

add_table_from_csv(
    "regression_influence_analysis.csv",
    "Potentially Influential Observations — All Flagged Records",
    filter_influential=True,
)

# ============================================================
# 7. LIMITATIONS
# ============================================================

add_heading("7. Limitations")

add_paragraph(
    "The dataset represents students from two Portuguese schools and should "
    "not be assumed to represent all student populations. The analysis is "
    "observational, so associations cannot establish causal relationships."
)

add_paragraph(
    "The dataset includes prior-period grades that are strongly related to "
    "the final grade. Their inclusion substantially increases explanatory "
    "power but changes the interpretation of the regression model. The "
    "reported R-squared is in-sample and no independent validation set was "
    "used to establish predictive performance."
)

add_paragraph(
    "The study-time groups have unequal sample sizes. The diagnostic results "
    "also indicate heteroskedasticity, non-normal residuals and potentially "
    "influential observations. Robust standard errors address one aspect "
    "of inference but do not resolve every modelling limitation."
)

# ============================================================
# 8. CONCLUSION
# ============================================================

add_heading("8. Conclusion")

add_paragraph(
    "The analysis demonstrates a complete statistical workflow, from "
    "data-quality assessment and exploratory analysis to hypothesis testing, "
    "regression modelling and diagnostic evaluation. Previous academic "
    "grades were the strongest observed correlates of final Mathematics "
    "performance. The inferential tests did not provide sufficient evidence "
    "of mean grade differences across study-time categories or between "
    "gender groups after multiple-testing adjustment."
)

add_paragraph(
    "The findings should be interpreted within the limitations of the "
    "dataset, observational design and regression diagnostics."
)

# ============================================================
# 9. DATASET REFERENCE
# ============================================================

add_heading("9. Dataset Reference")

add_paragraph(
    "Cortez, P. and Silva, A. (2008). Using data mining to predict secondary "
    "school student performance. In Proceedings of the 5th Future Business "
    "Technology Conference, pp. 5–12. UCI Machine Learning Repository: "
    "Student Performance Dataset."
)

add_paragraph(
    "Dataset URL: https://archive.ics.uci.edu/dataset/320/student+performance"
)

# ============================================================
# BUILD REPORT
# ============================================================

document.build(story)

print("\nPDF REPORT GENERATED SUCCESSFULLY")
print(f"REPORT LOCATION: {OUTPUT}")
print(f"FILE SIZE: {OUTPUT.stat().st_size / 1024:.2f} KB")
