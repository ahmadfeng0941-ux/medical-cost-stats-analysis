# Medical Cost Personal Analysis

Probability and Statistics group project by Ahmad Qubad, Zhanyar Yousif, Rashad Sarwar, and Blnd Saify . This is a Python statistical analysis of personal medical insurance charges, not prediction or machine learning; associations are not causal effects.

## Dataset and provenance

`dataset/insurance.csv` contains 1,338 rows and seven columns: age, sex, bmi, children, smoker, region, and charges. The dataset is listed on Kaggle at https://www.kaggle.com/datasets/mirichoi0218/insurance . This copy was fetched from the public mirror https://raw.githubusercontent.com/stedy/Machine-Learning-with-R-datasets/master/insurance.csv . The analysis finds zero missing cells and one exact duplicate. Verify license and attribution before redistribution; confirm the course's preferred original source.

## Setup and launch

```powershell
python -m pip install -r requirements.txt
jupyter notebook analysis.executed.ipynb
powershell -NoProfile -ExecutionPolicy Bypass -File .\start-app.ps1
```

For the app alone, `start-app.ps1` creates an isolated Python 3.12 environment and installs `requirements-app.txt`. This avoids the native Streamlit startup crash observed with the available Python 3.14 runtime. Run the launcher from PowerShell in the project folder.

Run from the repository root. The GUI accepts an alternative CSV with the same seven columns.

## Contents

- `analysis.ipynb` and `analysis.executed.ipynb`: seeded Python analysis and captured outputs.
- `app.py`: four-tab Streamlit data explorer, visual analysis, probability calculator, and test lab.
- `dataset/insurance.csv`: data used by notebook and app.
- `reports/Medical_Cost_Personal_Analysis_Report.pdf`: final report.
- `reports/Medical_Cost_Personal_Analysis_Presentation.pptx`: slides with notes.
- `figures/`: exported plot(s).
- `requirements.txt`: full notebook and report dependencies.
- `requirements-app.txt` and `start-app.ps1`: app-only dependencies and isolated Python 3.12 launcher.

The high-cost event is charges strictly above $20,000. Sampling uses a reproducible seed of 42. Tests include one-sample t, Welch t, one-way ANOVA, and chi-square; p-values and assumptions are described in the notebook. No result implies causality.

## GitHub publishing and team participation

Local branches and tags can be created here. To meet the public-repository, pull-request, and 8–12 real group-commit requirements, create/authenticate a GitHub repository and let each student make/review their own commits and PRs. Do not misattribute commits or claim unpublished branches are public. Suggested branches: `feature/eda-descriptive`, `feature/probability-inferential`, and `feature/gui-app`; tags: `v1.0-notebook` and `v2.0-gui`. After creating a public repo, add its remote and push branches/tags; open and merge PRs using the student accounts. GUI screenshots can be captured after running the app; none are fabricated here.

Suggested group presentation sections: Ahmad—dataset and descriptive statistics; Zhanyar—probability; Rashad—inference and correlations; Blnd Saify—GUI and limitations. Confirm the fourth student's preferred spelling and adapt roles to actual participation.
