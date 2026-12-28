"""Run with the main implementation's Python environment from the project root."""
import pandas as pd, numpy as np,json,sys
from pathlib import Path
dest=Path(__file__).resolve().parent/'source'
root=dest.parent.parent/'Week4_Task4_Core_Implementation'
sys.path.insert(0,str(root))
from src.data_processor import canonical_taluk
from src.module2_risk import compute_ahp_weights, normalize_indicator
from src.config import AHP_MATRIX, RISK_INDICATORS
weights,cr=compute_ahp_weights(AHP_MATRIX)
r=pd.read_csv(root/'outputs/module2_risk_mapping.csv').sort_values('risk_index',ascending=False)
raw=pd.read_csv(root/'data/raw/gwl_karnataka_clean.csv',usecols=['Tehsil','Year','GWL_m','Station'])
raw['key']=raw.Tehsil.map(canonical_taluk)
years=raw.groupby(['key','Year']).GWL_m.mean().unstack()
norm=np.stack([normalize_indicator(r[c].values) for c in RISK_INDICATORS],axis=1)
assert np.allclose(norm@weights,r.risk_index)
tal=[]
for i,(_,d) in enumerate(r.iterrows()):
 label='' if pd.isna(d.cgwb_category) else d.cgwb_category.replace('_','-').capitalize()
 tal.append(dict(name=d.Taluk.title(),district=d.District.title(),lat=d.lat,lon=d.lon,score=d.risk_index,c=int(d.risk_class),n=int(d.n_stations),stage=None if pd.isna(d.extraction_stage) else d.extraction_stage,ref=label,vals=[round(d[c],5) for c in RISK_INDICATORS],norm=norm[i].round(8).tolist(),years=[None if pd.isna(x) else round(x,3) for x in years.loc[d.Taluk]]))
test=pd.read_csv(root/'outputs/module1_test_predictions.csv')
stations=[]
for (t,d),g in test.groupby(['Station','District']):
 stations.append([t,d.title(),[[dt[:10],a,round(p,6)] for dt,a,p in zip(g.Date,g.actual_gwl_m,g.predicted_gwl_m)]])
meta=json.loads((root/'models/module1_best_model.json').read_text())
assert len(test)==16976 and len(tal)==177 and len(raw)==123391 and raw.Station.nunique()==2769
print(len(stations),[x for x in stations if x[0]=='Mariyammanahalli1'][:1],tal[0])
(dest/'data.json').write_text(json.dumps(dict(taluks=tal,stations=stations,w=weights.tolist(),metrics=meta),separators=(',',':'),allow_nan=False))
