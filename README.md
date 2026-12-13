# Student Performance Statistical Analysis

A comprehensive statistical analysis of student academic performance using Python. This project demonstrates practical skills in data cleaning, exploratory data analysis, statistical inference, regression modelling, and model diagnostics.

## Project Overview

This project investigates factors associated with students' final Mathematics grades using the Student Performance dataset from the UCI Machine Learning Repository.

The analysis follows a structured statistical workflow, beginning with data quality assessment and progressing through exploratory analysis, hypothesis testing, regression modelling, and diagnostic evaluation.

**Project type:** Applied Statistical Analysis  
**Dataset:** UCI Student Performance — Mathematics (`student-mat.csv`)  
**Observations:** 395 students  
**Variables:** 33  
**Primary outcome:** Final grade (`G3`)  
**Maximum grade:** 20  

## Objectives

- Assess the quality and structure of the dataset.
- Examine the distribution of students' final academic grades.
- Investigate relationships between academic, demographic, and behavioural variables.
- Test whether final grades differ across study-time categories and gender groups.
- Estimate regression models to identify factors associated with final academic performance.
- Evaluate model assumptions and identify potentially influential observations.
- Communicate findings through statistical tables, visualizations, and a structured PDF report.

## Tools and Technologies

- Python
- pandas
- NumPy
- SciPy
- statsmodels
- Matplotlib
- Seaborn
- ReportLab

## Project Structure

```text
statistical-analysis-portfolio/
│
├── data/
│   ├── raw/
│   │   └── student-mat.csv
│   │
│   └── processed/
│
├── notebooks/
│   └── analysis.ipynb
│
├── src/
│   ├── __init__.py
│   ├── data_quality.py
│   ├── exploratory_analysis.py
│   ├── hypothesis_testing.py
│   ├── regression_analysis.py
│   ├── model_diagnostics.py
│   └── generate_report.py
│
├── reports/
│   ├── data_quality_report.csv
│   ├── descriptive_statistics.csv
│   ├── categorical_summary.csv
│   ├── final_grade_distribution.csv
│   ├── grade_correlations.csv
│   ├── studytime_performance.csv
│   ├── hypothesis_test_results.csv
│   ├── regression_model_comparison.csv
│   ├── regression_model_1_coefficients.csv
│   ├── regression_model_2_coefficients.csv
│   ├── regression_diagnostics.csv
│   ├── regression_influence_analysis.csv
│   └── student_performance_statistical_analysis.pdf
│
├── visuals/
│   ├── final_grade_distribution.png
│   ├── grades_by_studytime.png
│   ├── first_period_vs_final_grade.png
│   ├── correlation_heatmap.png
│   ├── regression_residuals.png
│   ├── regression_residual_distribution.png
│   └── regression_qq_plot.png
│
├── requirements.txt
└── README.md
```

## Methodology

### 1. Data Quality Assessment

The dataset was examined for missing values, duplicate records, variable types, and unusual observations.

Key findings:
- 395 observations.
- 33 variables.
- No missing values.
- No duplicate rows or columns.
- Final grades ranged from 0 to 20.

Zero final grades were retained rather than automatically classified as missing observations.

### 2. Exploratory Data Analysis

Exploratory analysis examined grade distributions, study-time categories, and relationships between numerical variables.

Selected correlations with final grade (`G3`):

| Variable | Correlation |
|---|---:|
| Second-period grade (`G2`) | 0.905 |
| First-period grade (`G1`) | 0.801 |
| Mother's education (`Medu`) | 0.217 |
| Previous failures | -0.360 |
| Age | -0.162 |
| Study time | 0.098 |

The strongest positive associations were observed for previous-period academic grades.

These correlations describe statistical associations and do not establish causality.

### 3. Hypothesis Testing

Two inferential comparisons were conducted.

**Study time and final grades**

Welch's ANOVA was used to compare mean final grades across four study-time categories.

- F-statistic: 1.5921
- Degrees of freedom: 3 and 95.0192
- p-value: 0.19642

There was insufficient evidence to reject the null hypothesis of equal mean final grades across study-time categories at the 5% significance level.

**Gender and final grades**

A Welch two-sample t-test compared female and male students.

- t-statistic: -2.0651
- Degrees of freedom: 390.5694
- Unadjusted p-value: 0.03958
- Holm-adjusted p-value: 0.07915

The difference was not statistically significant at the 5% level after Holm adjustment.

### 4. Regression Analysis

Two ordinary least squares regression models were estimated using HC3 heteroskedasticity-robust standard errors.

**Model 1**

Included demographic, family, academic-history, and behavioural predictors, excluding the first- and second-period grades.

- R-squared: 0.1923
- Adjusted R-squared: 0.1669
- RMSE: 4.1122

**Model 2**

Extended Model 1 by including `G1` and `G2`.

- R-squared: 0.8325
- Adjusted R-squared: 0.8264
- RMSE: 1.8725

The second-period grade had a strong positive conditional association with final grade.

The reported R-squared values describe in-sample model fit. They should not be interpreted as independently validated predictive performance.

### 5. Model Diagnostics

The regression models were evaluated using statistical diagnostic tests and influence measures.

| Diagnostic | Result | Interpretation |
|---|---:|---|
| Breusch-Pagan | p < 0.001 | Evidence of heteroskedasticity |
| Jarque-Bera | p < 0.001 | Residuals depart from normality |
| Ramsey RESET | p = 0.521 | No significant evidence of specification problems under this test |

Additional influence analysis identified 30 potentially influential observations using the Cook's distance screening threshold of 4/n.

These observations were retained and examined rather than automatically removed.

HC3 robust standard errors were used to address heteroskedasticity in coefficient inference. They do not resolve every possible model limitation.

## Key Findings

1. Previous-period grades were the strongest observed correlates of final Mathematics performance.
2. Study-time categories did not show statistically significant differences in mean final grades under Welch's ANOVA.
3. The gender comparison was not statistically significant after multiple-testing adjustment.
4. Including previous-period grades substantially increased the explanatory power of the regression model.
5. Regression diagnostics identified heteroskedasticity, non-normal residuals, and potentially influential observations.
6. Statistical findings require interpretation within the limitations of the dataset and observational research design.

## Running the Project

### 1. Clone the repository

```bash
git clone YOUR_REPOSITORY_URL
cd statistical-analysis-portfolio
```

Replace `YOUR_REPOSITORY_URL` with the actual repository URL.

### 2. Create a virtual environment

Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```powershell
pip install -r requirements.txt
```

### 4. Obtain the dataset

Download the Student Performance dataset from the UCI Machine Learning Repository:

https://archive.ics.uci.edu/dataset/320/student+performance

Place `student-mat.csv` inside:

```text
data/raw/
```

The Mathematics CSV uses semicolon-separated values.

### 5. Run the analysis

Execute the scripts from the project root in this order:

```powershell
python .\src\data_quality.py
python .\src\exploratory_analysis.py
python .\src\hypothesis_testing.py
python .\src\regression_analysis.py
python .\src\model_diagnostics.py
python .\src\generate_report.py
```

The generated tables, visualizations, and PDF report are saved in the `reports/` and `visuals/` directories.

## Limitations

- The dataset represents students from two Portuguese schools and may not generalize to other populations.
- The analysis is observational and cannot establish causal relationships.
- Previous-period grades are strongly related to final grades.
- Model 2's explanatory performance is measured in-sample; independent predictive validation was not conducted.
- Diagnostic results indicate that some classical regression assumptions require caution.
- Potentially influential observations were flagged for review, not automatically excluded.

## Dataset Reference

Cortez, P. and Silva, A. (2008). *Using data mining to predict secondary school student performance.* Proceedings of the 5th Future Business Technology Conference, pp. 5–12.

UCI Machine Learning Repository: [Student Performance Dataset](https://archive.ics.uci.edu/dataset/320/student+performance).

## Skills Demonstrated

- Statistical analysis
- Data cleaning and quality assessment
- Exploratory data analysis
- Descriptive statistics
- Correlation analysis
- Hypothesis testing
- Welch's ANOVA
- Welch's t-test
- Multiple-testing correction
- Ordinary least squares regression
- Robust standard errors
- Regression diagnostics
- Influence analysis
- Statistical reporting and visualization

---

**Author:** TREVA OCHIENG  
**Field:** Applied Statistics and Data Analysis
