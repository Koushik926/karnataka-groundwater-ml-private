"""Run with the path of Week4_Task4_Core_Implementation as argument. No files in that directory are changed."""
import sys, hashlib
from pathlib import Path
import numpy as np, pandas as pd, xgboost as xgb
from sklearn.metrics import mean_absolute_error, r2_score
import sklearn
root=Path(sys.argv[1]).resolve()
sys.path.insert(0,str(root))
from src.data_processor import canonical_taluk
raw=root/'data/raw'
print('Versions',sys.version.split()[0],pd.__version__,np.__version__,sklearn.__version__,xgb.__version__)
for f in ['gwl_karnataka_clean.csv','rainfall_taluk_monthly.csv','../../outputs/module2_risk_mapping.csv']:
 print(f,hashlib.sha256((raw/f).read_bytes()).hexdigest())
d=pd.read_csv(raw/'gwl_karnataka_clean.csv',parse_dates=['Date'])
print(len(d),d.Station.nunique(),d.Date.min(),d.Date.max())
d['Taluk']=d.Tehsil.map(canonical_taluk)
d['day']=d.Date.dt.normalize()
keys=['Station','Latitude','Longitude','day']
d=d.groupby(keys,as_index=False).agg(y=('GWL_m','median'),Taluk=('Taluk','first'))
d['id']=d.groupby(keys[:-1]).ngroup()
print('site-days and sites',len(d),d.id.nunique())
g=d.groupby('id')
d['target']=g.y.shift(-1)
d['future']=g.day.shift(-1)
d['gap']=(d.future-d.day).dt.days
for j in range(1,4):d['prev'+str(j)]=g.y.shift(j)
d['sin']=np.sin(d.day.dt.month*np.pi/6)
d['cos']=np.cos(d.day.dt.month*np.pi/6)
d['month']=d.day.dt.to_period('M').dt.to_timestamp()-pd.offsets.MonthBegin(1)
rain=['rain_q','rain_prev_q','rain_12m']
r=pd.read_csv(raw/'rainfall_taluk_monthly.csv',parse_dates=['month'])
d=d.merge(r[['Taluk','month']+rain],how='left',validate='m:1')
d=d.dropna(subset=['prev3','target'])
print('eligible before interval filter',len(d))
d=d[d.gap.between(60,120)].copy()
print('rainfall missing',d[rain].isna().sum().to_dict())
tr=d[d.future<'2021-01-01'].copy()
te=d[d.day>='2021-01-01'].copy()
print('train/test/excluded',len(tr),len(te),len(d)-len(tr)-len(te))
print('test sites, unseen sites, fraction of pairs from seen sites',te.id.nunique(),len(set(te.id)-set(tr.id)),te.id.isin(tr.id).mean())
print('test origins',te.day.min(),te.day.max(),'last target',te.future.max(),'median interval (days)',te.gap.median())
print('missing rainfall train/test',tr[rain].isna().any(axis=1).sum(),te[rain].isna().any(axis=1).sum())
core=['y','prev1','prev2','prev3','sin','cos','Latitude','Longitude']
for label,cols in [('dry',core),('wet',core+rain)]:
 m=xgb.XGBRegressor(n_estimators=300,max_depth=6,learning_rate=0.05,subsample=0.8,colsample_bytree=0.8,random_state=0,objective='reg:squarederror',n_jobs=4)
 m.fit(tr[cols],tr.target)
 te[label]=m.predict(te[cols])
te['year']=te.day.dt.year
def results(t):
 print(len(t),[(k,*[round(float(a),5) for a in (np.mean((t.target-t[k])**2)**.5,mean_absolute_error(t.target,t[k]),r2_score(t.target,t[k]) if len(t)>1 else np.nan)]) for k in ['y','dry','wet']])
results(te)
for y,t in te.groupby('year'):print(y,end=' ');results(t)
for kind,t in te.groupby(te.id.isin(tr.id)):print('seen',kind,end=' ');results(t)
for k in ['y','dry','wet']:te[k+'_sq']=(te.target-te[k])**2
a=te.groupby('id').agg(n=('id','size'),p=('y_sq','sum'),dry=('dry_sq','sum'),wet=('wet_sq','sum')).to_numpy()
rng=np.random.default_rng(160)
b=np.array([a[rng.integers(len(a),size=len(a))].sum(axis=0) for _ in range(2000)])
for j in [1,2]:
 print('gain',j,np.quantile(np.sqrt(b[:,j]/b[:,0])-np.sqrt(b[:,3]/b[:,0]),[.025,.975]),'sites improved',sum(a[:,3]<a[:,j]))
from src.config import AHP_MATRIX
from src.module2_risk import compute_ahp_weights, compute_risk_index, classify_risk
all_risk=pd.read_csv(root/'outputs/module2_risk_mapping.csv')
weights,ratio=compute_ahp_weights(AHP_MATRIX)
scores=compute_risk_index(all_risk,weights)
np.testing.assert_allclose(scores,all_risk.risk_index,rtol=0,atol=1e-12)
np.testing.assert_array_equal(classify_risk(scores),all_risk.risk_class)
print('indicator weights, consistency ratio',weights,ratio)
print('verified scores and classes',len(all_risk))
risk=all_risk.dropna(subset=['cgwb_category'])
print(pd.crosstab(risk.risk_label,risk.cgwb_category))
print(risk.groupby([risk.risk_class>=3,risk.cgwb_category.isin(['critical','over_exploited'])]).current_depth.agg(['mean','size']))
for seed in [1,2,3,4,5]:
 scores=[]
 for cols in [core,core+rain]:
  m.set_params(random_state=seed)
  m.fit(tr[cols],tr.target)
  scores.append(float(np.mean((te.target-m.predict(te[cols]))**2)**.5))
 print('seed',seed,scores, scores[0]-scores[1])
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams['pdf.fonttype']=42
fig,ax=plt.subplots(2,1,figsize=(3.48,3.64),height_ratios=[1.05,1],layout='constrained')
plt.rcParams.update({'font.size':8})
for i,(k,lab,c) in enumerate([('y','Latest depth','#596777'),('dry','Trees without rain','#257575'),('wet','Trees with rain','#153553')]):
 v=np.mean((te.target-te[k])**2)**.5
 ax[0].barh(2-i,v,color=c,height=.58)
 ax[0].text(v+.04,2-i,f'{v:.3f}',va='center',fontsize=8)
ax[0].set(yticks=[2,1,0],yticklabels=['Latest depth','Trees without rain','Trees with rain'],xlim=(0,3.65),xlabel='Test RMSE (m)')
ax[1].axvline(0,color='black',lw=.7)
for j,(year,t) in enumerate(te[te.year<2024].groupby('year')):
 v=np.mean((t.target-t.dry)**2)**.5-np.mean((t.target-t.wet)**2)**.5
 ax[1].barh(2-j,v,height=.55,color='#257575' if v>0 else '#9e4822')
 ax[1].text(v+(.002 if v>0 else -.002),2-j,f'{v:+.3f}',ha='left' if v>0 else 'right',va='center',fontsize=8)
ax[1].set(yticks=[2,1,0],yticklabels=['2021','2022','2023'],xlim=(-.055,.106),xlabel='RMSE reduction from rainfall (m)')
for a in ax:
 a.spines[['top','right','left']].set_visible(False)
 a.tick_params(labelsize=8,axis='both',length=2)
 a.xaxis.label.set_size(8)
fig.savefig('performance.pdf')
fig.savefig('performance.png',dpi=220)

# Recreate the point map including the one unit without a comparison label.
risk=all_risk

fig,ax=plt.subplots(figsize=(3.48,3.26),layout='constrained')
for l,c,s in zip(['Low','Moderate','High','Very High'],['#8b9bac','#187977','#be5c18','#771b37'],['o','s','^','D']):
 a=risk[risk.risk_label==l];ax.scatter(a.lon,a.lat,c=c,s=14 if len(a)>40 else 25,marker=s,label=f'{l} ({len(a)})',lw=.35,ec='white')
ax.legend(loc='lower center',bbox_to_anchor=(0.5,1.015),ncol=2,fontsize=8,
          frameon=False,handletextpad=.25,columnspacing=1.15,borderaxespad=0)
ax.tick_params(labelsize=8)
ax.set_xlabel('Longitude (degrees east)',size=8)
ax.set_ylabel('Latitude (degrees north)',size=8)
ax.spines[['right','top']].set_visible(False)
fig.savefig('screen.pdf')
