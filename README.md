# Medical Cost Personal Analysis

Probability and Statistics group project by Ahmad Qubad, Zhanyar Yousif, Rashad Sarwar, and Blnd Saify . This is a Python statistical analysis of personal medical insurance charges, not prediction or machine learning; associations are not causal effects.

## Dataset and provenance

`dataset/insurance.csv` contains 1,338 rows and seven columns: age, sex, bmi, children, smoker, region, and charges. The dataset is listed on Kaggle at https://www.kaggle.com/datasets/mirichoi0218/insurance . This copy was fetched from the public mirror https://raw.githubusercontent.com/stedy/Machine-Learning-with-R-datasets/master/insurance.csv . The analysis finds zero missing cells and one exact duplicate. Verify license and attribution before redistribution; confirm the course's preferred original source.

## Setup and launch

Use Python 3.12 for notebook and app execution. From PowerShell in the repository root:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m notebook analysis.executed.ipynb
```

Run the GUI in the same environment with `.\.venv\Scripts\python.exe -m streamlit run app.py`. Run app regression tests with `.\.venv\Scripts\python.exe -m unittest discover -s tests -v`. Python 3.14 caused a native Streamlit crash on the tested Windows setup; use Python 3.12 and launch from the repository root. `start-app.ps1` is an app-only alternative that creates `.venv312` and installs `requirements-app.txt`.

## Contents

- `analysis.ipynb` and `analysis.executed.ipynb`: seeded Python analysis and captured outputs.
- `app.py`: four-tab Streamlit data explorer, visual analysis, probability calculator, and test lab.
- `dataset/insurance.csv`: data used by notebook and app.
- `reports/Medical_Cost_Personal_Analysis_Report.pdf`: final report.
- `reports/Medical_Cost_Personal_Analysis_Presentation.pptx`: slides with notes.
- `figures/`: exported plot(s).
- `requirements.txt`: dependencies for the notebook, tests, app, and report tooling.
- `tests/test_app.py`: standard-library `unittest` plus Streamlit `AppTest` coverage for all four tabs, five chart options, and five hypothesis-test options. Run it with `.\.venv\Scripts\python.exe -m unittest discover -s tests -v`.

The high-cost event is charges strictly above $20,000. Sampling uses a reproducible seed of 42. Tests include one-sample t, Welch t, one-way ANOVA, and chi-square; p-values and assumptions are described in the notebook. No result implies causality.

## Research questions answered with results

1. **Average cost:** mean $13,270.42; median $9,382.03. Mean exceeds median because charges are right-skewed.
2. **Smokers vs non-smokers:** $32,050.23 vs $8,434.27 mean charges; Welch p=5.89e-103. This is observational, not causal.
3. **Age:** Pearson r=0.299 (p=4.89e-29), Spearman rho=0.534 (p=1.13e-99), positive association.
4. **BMI:** Pearson r=0.198 (p=2.46e-13), Spearman rho=0.119 (p=1.19e-05), weaker than age.
5. **Region:** ANOVA p=0.031; Levene p=0.00086 indicates unequal variances; Alexander-Govern robust p=0.051. The result is borderline and variance-sensitive.
6. **Charges above $20,000:** 273/1,338 = 20.40% empirically.
7. **95% confidence interval:** sample n=240 drawn without replacement; FPC=0.9062; approximate interval $11,571.57?$14,381.37 for the finite dataset mean.
8. **Strongest raw relationship:** smoking point-biserial r=0.787 (p=8.27e-283), followed by age Spearman rho=0.534 and BMI Pearson r=0.198. These are not causal estimates.

The dataset's recruitment process is undocumented and may not yield a random or representative sample of insured people. The file has zero missing cells and one exact duplicate; duplicate sensitivity is shown in the notebook and report.

## GitHub publication status

The public repository is `https://github.com/ahmadfeng0941-ux/medical-cost-stats-analysis`. `main`, feature branches, and release tags are pushed. These audit corrections and expanded tests are currently local on `feature/their-task` and still need a push and PR merge before they appear on `main`. Existing history includes assistant-created commits; it does not satisfy 8–12 authentic student commits. Each student must make and review real substantive work under their own GitHub account. No GUI screenshots are included; capture real app screenshots if claiming that extra credit. The brief says 2–3 students, while the listed team has four; confirm group size with the instructor.


Suggested group presentation sections: Ahmad—dataset and descriptive statistics; Zhanyar—probability; Rashad—inference and correlations; Blnd Saify—GUI and limitations. Confirm the fourth student's preferred spelling and adapt roles to actual participation.
