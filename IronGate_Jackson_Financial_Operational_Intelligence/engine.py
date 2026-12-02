import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import roc_auc_score,brier_score_loss,mean_absolute_error
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

def build():
 r=np.random.default_rng(42); n=250000
 day=r.integers(0,731,n); dept=r.integers(0,15,n); facility=r.integers(0,6,n); acuity=r.integers(1,6,n); prior=r.poisson(2,n); planned=r.integers(0,2,n)
 cost=np.round(np.exp(7.1+.34*acuity+.09*dept+.12*prior+.25*planned+.0003*day+r.normal(0,.45,n)),2)
 revenue=np.round(cost*r.uniform(.65,1.55,n),2)
 d=pd.DataFrame(dict(encounter=np.arange(n),date=pd.Timestamp('2024-01-01')+pd.to_timedelta(day,unit='D'),facility=facility+1,department=dept+1,acuity=acuity,prior_visits=prior,planned_procedure=planned,cost=cost,revenue=revenue)); d['margin']=d.revenue-d.cost; d['high_cost']=(d.cost>=10000).astype(int)
 x=d[['department','facility','acuity','prior_visits','planned_procedure']]; train=day<548
 m=LogisticRegression(max_iter=500).fit(x[train],d.high_cost[train]); test=d.loc[~train].copy(); test['risk']=m.predict_proba(x[~train])[:,1]
 # Independent daily budget forecast series with predictable calendar and seasonal drivers.
 g=pd.MultiIndex.from_product([range(731),range(1,16)],names=['day','department']).to_frame(index=False); dayg=g.day.to_numpy(); g['weekday']=dayg%7; g['sin']=np.sin(dayg*2*np.pi/365.25); g['cos']=np.cos(dayg*2*np.pi/365.25); g['expense']=np.maximum(0,40000+4500*g.department+18000*g.sin+9000*(g.weekday<5)+30*g.day+r.normal(0,5000,len(g)))
 cols=['day','department','weekday','sin','cos']; tr=g.day<548; model=HistGradientBoostingRegressor(max_iter=120).fit(g.loc[tr,cols],g.loc[tr,'expense']); ev=g.loc[~tr].copy(); ev['prediction']=model.predict(ev[cols]); base=g.loc[tr].groupby('department').expense.mean(); metrics=dict(auc=roc_auc_score(test.high_cost,test.risk),brier=brier_score_loss(test.high_cost,test.risk),mae=mean_absolute_error(ev.expense,ev.prediction),baseline=mean_absolute_error(ev.expense,ev.department.map(base)),test=len(test)); return d,test,ev,metrics
DOCS={
 'Cost variance review':'Compare actual expense with budget by department. Investigate volume, case mix and unit cost before escalating material variance.',
 'High-cost review':'Use pre-service risk estimates to prioritize financial review and resource planning. Never deny care using a financial score.',
 'Reimbursement reconciliation':'Reconcile remittances to encounter identifiers; investigate unmatched payments and timing differences.',
 'Capacity planning':'Review expected demand, staffing and supply needs together. Escalate unusual utilization to operational leaders.',
 'Data governance':'Apply least privilege, audit logging and approved access to clinical and financial data.',
 'Budget forecasting':'Compare forecasts with actual expenses and baseline methods; monitor forecast error and drift.',
 'Revenue integrity':'Review coding documentation and payer requirements with qualified staff before submitting claims.',
 'Financial reporting':'Document reporting periods, cost allocation definitions and margin methodology.',
 'Procurement':'Follow approved vendor registration, competitive procurement and conflict disclosure procedures.',
 'Patient access':'Financial analysis must not restrict medically necessary services.',
 'Supply expense':'Review utilization and purchase price variance with supply chain teams.',
 'Model monitoring':'Assess calibration, subgroup performance and temporal drift before production deployment.',
 'Privacy':'Use approved data environments and synthetic data for external demonstrations.',
 'Exception management':'Assign variance exceptions to accountable owners and track resolution.',
 'Cost allocation':'Reconcile direct and indirect cost allocation with finance before interpreting department margins.'}
def search(q):
 keys=list(DOCS); v=TfidfVectorizer(stop_words='english'); a=v.fit_transform([k+' '+DOCS[k] for k in keys]); s=cosine_similarity(v.transform([q]),a)[0]; return [(keys[i],DOCS[keys[i]],float(s[i])) for i in np.argsort(-s)[:3] if s[i]>0]
def analytics(d,q):
 q=q.lower(); key='facility' if 'facility' in q or 'hospital' in q else 'department'; t=d.groupby(key).agg(encounters=('encounter','count'),cost=('cost','sum'),revenue=('revenue','sum'),margin=('margin','sum')); t['margin_pct']=100*t.margin/t.revenue; sort='margin' if 'margin' in q else 'revenue' if 'revenue' in q else 'cost'; return t.sort_values(sort,ascending='lowest' in q or 'negative' in q)
