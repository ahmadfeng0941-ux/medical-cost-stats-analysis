from pathlib import Path
import contextlib, io, json, os, traceback
import numpy as np
import pandas as pd
import nbformat
from IPython.display import display

project=Path(__file__).parent
os.chdir(project)
nb=nbformat.read(str(project/'analysis.ipynb'),as_version=4)
namespace={'__name__':'__main__','display':display}
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
for i,cell in enumerate(nb.cells):
    if cell.cell_type!='code': continue
    try:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            exec(compile(cell.source,f'notebook_cell_{i}','exec'),namespace)
        cell.execution_count=i+1
        print('PASS notebook code cell',i)
    except Exception as exc:
        print('FAIL notebook code cell',i,type(exc).__name__,str(exc))
        raise
# Save every plot generated in the visualization cell.
for num in plt.get_fignums():
    plt.figure(num).savefig(project/'figures'/f'analysis-{num}.png',dpi=120,bbox_inches='tight')
# Output text plus rich display representations, without relying on a Jupyter kernel process.
from html import escape
from IPython.display import HTML
for cell in nb.cells:
    if cell.cell_type!='code': continue
    # Keep code cells reproducible with execution metadata; textual outputs are emitted by a second clean pass.
    cell.outputs=[]
# Execute into capture-enabled custom display so notebooks retain readable tabular output.
def capt_display(value):
    if isinstance(value,(pd.DataFrame,pd.Series)):
        print(value.to_string())
    elif hasattr(value,'data') and isinstance(value.data,(pd.DataFrame,pd.Series)):
        print(value.data.to_string())
    else:
        print(value)
namespace={'__name__':'__main__','display':capt_display}
for i,cell in enumerate(nb.cells):
    if cell.cell_type!='code':continue
    buf=io.StringIO()
    with contextlib.redirect_stdout(buf),contextlib.redirect_stderr(buf):exec(compile(cell.source,f'notebook_cell_{i}','exec'),namespace)
    text=buf.getvalue()
    cell.outputs=[nbformat.v4.new_output('stream',name='stdout',text=text)] if text else []
    cell.execution_count=i+1
# Supplement results artifact for report generation.
ns=namespace
df=ns['df']; c=df.charges; smoker=df.smoker.eq('yes'); high=c>20000
pearson={f: [float(ns['stats'].pearsonr(df[f],c).statistic),float(ns['stats'].pearsonr(df[f],c).pvalue)] for f in ['age','bmi','children']}
spearman={f: [float(ns['stats'].spearmanr(df[f],c).statistic),float(ns['stats'].spearmanr(df[f],c).pvalue)] for f in ['age','bmi','children']}
region_groups=[g.charges.to_numpy() for _,g in df.groupby('region',sort=True)]
levene=ns['stats'].levene(*region_groups,center='median'); robust=ns['stats'].alexandergovern(*region_groups)
results={
 'n':len(df),'variables':df.shape[1],'missing':int(df.isna().sum().sum()),'duplicates':int(df.duplicated().sum()),
 'mean':float(c.mean()),'median':float(c.median()),'mode':float(c.mode().iloc[0]),'mode_frequency':int(c.value_counts().max()),'variance_sample':float(c.var()),'variance_population':float(c.var(ddof=0)),'sd':float(c.std()),'min':float(c.min()),'max':float(c.max()),'range':float(c.max()-c.min()),'q1':float(c.quantile(.25)),'q3':float(c.quantile(.75)),'p5':float(c.quantile(.05)),'p95':float(c.quantile(.95)),'lower_fence':float(ns['lower_fence']),'upper_fence':float(ns['upper_fence']),'outliers':int(ns['outlier_mask'].sum()),
 'smoker_mean':float(df.loc[smoker,'charges'].mean()),'nonsmoker_mean':float(df.loc[~smoker,'charges'].mean()),'smoker_n':int(smoker.sum()),'nonsmoker_n':int((~smoker).sum()),'smoking_point_biserial':float(ns['smoking_point_biserial'].statistic),'smoking_point_biserial_p':float(ns['smoking_point_biserial'].pvalue),'deduplicated_n':int(len(ns['deduplicated'])),'deduplicated_mean':float(ns['deduplicated'].charges.mean()),'deduplicated_p_high':float((ns['deduplicated'].charges>20000).mean()),'deduplicated_smoker_mean':float(ns['deduplicated'].loc[ns['deduplicated'].smoker.eq('yes'),'charges'].mean()),
 'high_count':int(high.sum()),'p_high':float(high.mean()),'p_complement':float((~high).mean()),'joint_count':int((smoker&high).sum()),'p_joint':float((smoker&high).mean()),'p_high_smoker':float((smoker&high).sum()/smoker.sum()),'smoker_probability':float(smoker.mean()),'binomial_exact_2_of_7':float(ns['p_exact']),'binomial_expected':float(ns['binomial_expected']),'binomial_variance':float(ns['binomial_variance']),'normal_tail_20k':float(ns['normal_tail']),'normal_z':float(ns['normal_z']),'shapiro_w':float(ns['shapiro_w']),'shapiro_p':float(ns['shapiro_p']),
 'sample_mean':float(ns['ci_mean']),'fpc':float(ns['fpc']),'ci_low':float(ns['ci_low']),'ci_high':float(ns['ci_high']),'t1':float(ns['t1'].statistic),'p1':float(ns['t1'].pvalue),'welch_t':float(ns['t2'].statistic),'welch_p':float(ns['t2'].pvalue),'anova_f':float(ns['t3'].statistic),'anova_p':float(ns['t3'].pvalue),'chi2':float(ns['chi2']),'chi_p':float(ns['chi_p']),'chi_expected_min':float(ns['expected'].min()),
 'pearson_age':pearson['age'][0],'pearson_age_p':pearson['age'][1],'spearman_age':spearman['age'][0],'spearman_age_p':spearman['age'][1],'pearson_bmi':pearson['bmi'][0],'pearson_bmi_p':pearson['bmi'][1],'spearman_bmi':spearman['bmi'][0],'spearman_bmi_p':spearman['bmi'][1],'correlations':ns['correlations'].to_dict(orient='records'),
 'levene_f':float(levene.statistic),'levene_p':float(levene.pvalue),'welch_anova_stat':float(robust.statistic),'welch_anova_p':float(robust.pvalue),
 'age_groups':{str(k):{'count':int(v['count']),'mean':float(v['mean']),'median':float(v['median'])} for k,v in ns['age_summary'].iterrows()},
 'sex_groups':{str(k):{'n':int(v['count']),'mean':float(v['mean']),'median':float(v['median']),'sd':float(v['std'])} for k,v in ns['sex_summary'].iterrows()},
 'region_groups':{str(k):{'n':int(v['count']),'mean':float(v['mean']),'median':float(v['median']),'sd':float(v['std'])} for k,v in ns['region_summary'].iterrows()},
 'region_means':{str(k):float(v) for k,v in df.groupby('region').charges.mean().items()}
}
for key,pv in [('decision_t1',results['p1']),('decision_welch',results['welch_p']),('decision_anova',results['anova_p']),('decision_chi',results['chi_p'])]:results[key]='Reject H0' if pv<.05 else 'Fail to reject H0'
(project/'reports'/'results.json').write_text(json.dumps(results,indent=2),encoding='utf-8')
nbformat.write(nb,str(project/'analysis.executed.ipynb'))
print('Notebook outputs saved; results.json refreshed.')
