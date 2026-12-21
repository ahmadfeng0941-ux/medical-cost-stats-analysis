from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from scipy.stats import binom
import streamlit as st

st.set_page_config(page_title="Medical Cost Statistics Lab", page_icon="📊", layout="wide")
st.title("Medical Cost Personal Analysis")
st.caption("Probability & Statistics • descriptive and inferential analysis • association is not causation")
DATA_PATH = Path(__file__).parent / "dataset" / "insurance.csv"
@st.cache_data
def load_data(uploaded):
    if uploaded is not None:
        return pd.read_csv(uploaded)
    return pd.read_csv(DATA_PATH)
uploaded = st.sidebar.file_uploader("Optional replacement CSV", type="csv")
df = load_data(uploaded)
required = {"age", "sex", "bmi", "children", "smoker", "region", "charges"}
if not required.issubset(df.columns):
    st.error(f"CSV is missing columns: {sorted(required - set(df.columns))}")
    st.stop()
threshold = st.sidebar.number_input("High-cost threshold (USD; strictly greater)", min_value=0, value=20000, step=1000)
alpha = st.sidebar.selectbox("Significance level α", [0.01, 0.05, 0.10], index=1)
tabs = st.tabs(["Data Explorer", "Descriptive & Visuals", "Probability", "Hypothesis Testing Lab"])
with tabs[0]:
    st.subheader("Dataset explorer")
    a,b,c=st.columns(3); a.metric("Rows", f"{len(df):,}"); b.metric("Variables", df.shape[1]); c.metric("Missing cells", int(df.isna().sum().sum()))
    st.write("Exact duplicate rows:", int(df.duplicated().sum()))
    st.dataframe(df.head(100), width="stretch")
    st.subheader("Column summary"); st.dataframe(df.describe(include="all").T, width="stretch")
    st.subheader("Missing-value filter")
    missing_only=st.checkbox("Show only rows with missing values")
    shown=df[df.isna().any(axis=1)] if missing_only else df
    st.dataframe(shown.head(200), width="stretch")
    numeric=[x for x in df.select_dtypes(include="number").columns]
    col=st.selectbox("Inspect numerical variable", numeric)
    q1,q3=df[col].quantile([.25,.75]); iqr=q3-q1
    lo,hi=q1-1.5*iqr,q3+1.5*iqr
    out=(df[col]<lo)|(df[col]>hi)
    st.write(f"Tukey outlier fences: {lo:,.3f} to {hi:,.3f}; flagged {int(out.sum())} rows.")
    if st.checkbox("Show only rows outside selected variable's Tukey fences"):
        st.dataframe(df.loc[out], width="stretch")
with tabs[1]:
    st.subheader("Descriptive statistics")
    selected=st.selectbox("Variable", df.select_dtypes(include="number").columns.tolist(), index=list(df.select_dtypes(include="number").columns).index("charges"))
    x=df[selected]; q1,med,q3=x.quantile([.25,.5,.75]); iqr=q3-q1
    descriptive_values = {"Mean":x.mean(), "Median":med, "Mode(s)":", ".join(f"{m:,.4f}" for m in x.mode().tolist()), "Range":x.max()-x.min(), "Sample variance":x.var(), "Sample SD":x.std(), "Q1":q1, "Q3":q3, "P5":x.quantile(.05), "P95":x.quantile(.95), "Tukey outlier count":int(((x < q1-1.5*iqr) | (x > q3+1.5*iqr)).sum())}
    descriptive = pd.DataFrame([(k, f"{v:,.3f}" if isinstance(v, (int, float, np.number)) else str(v)) for k,v in descriptive_values.items()], columns=["Measure", "Value"])
    st.dataframe(descriptive, hide_index=True)
    chart=st.selectbox("Chart type",["Histogram","Box plot","Bar chart","Scatter plot","Correlation heatmap"])
    fig,ax=plt.subplots(figsize=(9,5))
    if chart=="Histogram":
        sns.histplot(data=df,x=selected,bins=30,kde=True,ax=ax)
    elif chart=="Box plot":
        categorical=st.selectbox("Group by",["smoker","sex","region"]); sns.boxplot(data=df,x=categorical,y=selected,ax=ax)
    elif chart=="Bar chart":
        categorical=st.selectbox("Group by",["smoker","sex","region"]); sns.barplot(data=df,x=categorical,y=selected,errorbar=("ci",95),ax=ax)
    elif chart=="Scatter plot":
        xx=st.selectbox("X variable",["age","bmi","children"]); sns.scatterplot(data=df,x=xx,y=selected,hue="smoker",alpha=.55,ax=ax)
    else:
        numeric=df.select_dtypes(include="number").columns; sns.heatmap(df[numeric].corr(),annot=True,cmap="vlag",center=0,ax=ax)
    st.pyplot(fig); plt.close(fig)
    st.subheader("Group means")
    group=st.selectbox("Compare groups",["smoker","sex","region"]); st.dataframe(df.groupby(group).charges.agg(["count","mean","median","std"]).round(2))
with tabs[2]:
    st.subheader("Empirical probability calculator")
    hi=df.charges>threshold; sm=df.smoker.eq("yes"); n=len(df)
    st.write(f"P(charges > ${threshold:,.0f}) = {hi.sum()}/{n} = {hi.mean():.3%}")
    st.write(f"Complement P(charges ≤ ${threshold:,.0f}) = {(~hi).sum()}/{n} = {(~hi).mean():.3%}")
    st.write(f"Joint P(smoker AND high cost) = {(sm&hi).sum()}/{n} = {(sm&hi).mean():.3%}")
    st.write(f"Conditional P(high cost | smoker) = {(sm&hi).sum()}/{sm.sum()} = {(sm&hi).sum()/sm.sum():.3%}")
    p=sm.mean(); trials=st.number_input("Independent draws for binomial",min_value=1,value=7); k=st.number_input("Number of smokers",min_value=0,value=2,max_value=int(trials))
    st.write(f"P(X={k}) = {binom.pmf(k,int(trials),p):.3%}; E[X]={trials*p:.3f}; Var(X)={trials*p*(1-p):.3f}. Assumes independent draws with fixed p.")
    ch=df.charges; z=(threshold-ch.mean())/ch.std(ddof=1)
    st.write(f"Expected charges E[X]=${ch.mean():,.2f}; empirical population variance=${ch.var(ddof=0):,.2f}².")
    st.write(f"Normal approximation P(X > ${threshold:,.0f})={stats.norm.sf(z):.3%}; empirical probability={hi.mean():.3%}. Charges are right-skewed, so treat the normal estimate cautiously.")
with tabs[3]:
    st.subheader("Hypothesis testing lab")
    numeric_columns = df.select_dtypes(include="number").columns.tolist()
    categorical_columns = df.select_dtypes(exclude="number").columns.tolist()
    test = st.selectbox("Test", ["One-sample t-test", "Independent Welch t-test", "One-way ANOVA", "Chi-square test", "Pearson / Spearman correlation"])
    pv = None
    if test == "One-sample t-test":
        response = st.selectbox("Numeric response", numeric_columns, index=numeric_columns.index("charges"), key="one_sample_response")
        benchmark = st.number_input("Null-hypothesis mean (USD)", value=10000.0, step=500.0)
        result = stats.ttest_1samp(df[response], popmean=benchmark)
        pv = result.pvalue
        st.write(f"H0: mean {response} = ${benchmark:,.2f}; t={result.statistic:.4f}, p={result.pvalue:.5g}.")
    elif test == "Independent Welch t-test":
        response = st.selectbox("Numeric response", numeric_columns, index=numeric_columns.index("charges"), key="welch_response")
        grouping = st.selectbox("Grouping variable", categorical_columns, index=categorical_columns.index("smoker"), key="welch_group")
        groups = sorted(df[grouping].dropna().unique())
        first_label = st.selectbox("First group", groups, index=0, key="welch_first")
        second_label = st.selectbox("Second group", groups, index=1 if len(groups)>1 else 0, key="welch_second")
        if first_label == second_label:
            st.warning("Choose two distinct group values to run the Welch test.")
        else:
            first = df.loc[df[grouping] == first_label, response].dropna()
            second = df.loc[df[grouping] == second_label, response].dropna()
            result = stats.ttest_ind(first, second, equal_var=False)
            pv = result.pvalue
            st.write(f"{grouping}: {first_label} mean=${first.mean():,.2f} (n={len(first)}); {second_label} mean=${second.mean():,.2f} (n={len(second)}). Welch t={result.statistic:.4f}, p={result.pvalue:.5g}.")
    elif test == "One-way ANOVA":
        response = st.selectbox("Numeric response", numeric_columns, index=numeric_columns.index("charges"), key="anova_response")
        grouping = st.selectbox("Grouping variable", categorical_columns, index=categorical_columns.index("region"), key="anova_group")
        groups = [part[response].dropna().to_numpy() for _,part in df.groupby(grouping, observed=True)]
        result = stats.f_oneway(*groups)
        pv = result.pvalue
        st.write(f"H0: mean {response} equal across {grouping} groups; F={result.statistic:.4f}, p={result.pvalue:.5g}.")
    elif test == "Chi-square test":
        row_variable = st.selectbox("Row categorical variable", categorical_columns, index=categorical_columns.index("smoker"), key="chi_row")
        col_variable = st.selectbox("Column variable", [*categorical_columns, "high_cost"], index=len(categorical_columns), key="chi_column")
        categorical_frame = df.copy()
        if col_variable == "high_cost":
            cutoff = st.number_input("High-cost threshold (charges > USD)", min_value=0.0, value=20000.0, step=1000.0, key="chi_cutoff")
            categorical_frame[col_variable] = df.charges > cutoff
        contingency_table = pd.crosstab(categorical_frame[row_variable], categorical_frame[col_variable])
        statistic, pv, dof, expected_counts = stats.chi2_contingency(contingency_table)
        st.dataframe(contingency_table)
        st.write(f"H0: {row_variable} and {col_variable} are independent; chi-square={statistic:.4f}, df={dof}, p={pv:.5g}; minimum expected count={expected_counts.min():.2f}.")
    else:
        predictor = st.selectbox("Numeric predictor", numeric_columns, index=numeric_columns.index("age"), key="corr_predictor")
        response = st.selectbox("Numeric response", numeric_columns, index=numeric_columns.index("charges"), key="corr_response")
        pearson = stats.pearsonr(df[predictor], df[response])
        spearman = stats.spearmanr(df[predictor], df[response])
        pv = pearson.pvalue
        st.write(f"Pearson r={pearson.statistic:.4f}, p={pearson.pvalue:.5g}; Spearman rho={spearman.statistic:.4f}, p={spearman.pvalue:.5g}.")
    if pv is not None and not np.isnan(pv):
        decision = "reject" if pv < alpha else "fail to reject"
        st.info(f"At alpha={alpha:.2f}, {decision} the selected null hypothesis. A p-value is not the probability that H0 is true; association does not establish causation.")
st.caption("Educational statistics project. Results describe this dataset and should not be interpreted as medical, insurance, or causal advice.")
