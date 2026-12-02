import streamlit as st
from engine import build,search,analytics
st.set_page_config(page_title='IronGate | Healthcare Financial Intelligence',layout='wide')
st.title('Healthcare Financial & Operational Intelligence')
st.caption('Prepared for Jackson Health System • IronGate Data Solutions LLC • Independent synthetic demonstration')
st.info('Bring AI to your data. Not your data to AI.  |  Save time. Reduce costs. Minimize security risks.')
@st.cache_data
def load(): return build()
d,test,ev,m=load()
page=st.sidebar.radio('Explore',['Executive Overview','Ask Your Data','Ask Your Knowledge','Predictive Intelligence','AI Financial Intelligence Copilot','Technology & Value'])
st.sidebar.caption('Simulated Cortex capabilities; no live Snowflake connection.')
if page=='Executive Overview':
 f=st.sidebar.multiselect('Facilities',sorted(d.facility.unique()),default=sorted(d.facility.unique())); a=d[d.facility.isin(f)]; c=st.columns(4)
 for col,label,val in zip(c,['Encounters','Total cost','Reimbursement','Net margin'],[f'{len(a):,}',f'${a.cost.sum():,.0f}',f'${a.revenue.sum():,.0f}',f'${a.margin.sum():,.0f}']): col.metric(label,val)
 st.line_chart(a.groupby(a.date.dt.to_period('M').astype(str))[['cost','revenue']].sum()); st.dataframe(analytics(a,'department cost'))
elif page in ['Ask Your Data','AI Financial Intelligence Copilot']:
 q=st.text_input('Ask about costs, revenue or margins by department or facility','Which departments have the highest costs?'); st.caption('Rule-based analytics: grouping and ranking only; not an unrestricted natural-language engine.'); st.dataframe(analytics(d,q));
 if page.startswith('AI'):
  st.metric('Held-out encounters with risk ≥ 50%',int((test.risk>=.5).sum())); st.subheader('Relevant fictional guidance');
  for k,t,s in search(q+' cost variance review'): st.markdown('**'+k+'** — '+t)
elif page=='Ask Your Knowledge':
 q=st.text_input('Search fictional policies','How should we investigate cost variance?'); hits=search(q)
 for k,t,s in hits: st.markdown('**'+k+'** — '+t); st.caption(f'TF-IDF similarity: {s:.2f}')
 if not hits: st.warning('No matching guidance found.')
elif page=='Predictive Intelligence':
 st.subheader('High-cost encounter risk (≥ $10,000)'); st.write(f"Temporal holdout ROC AUC: {m['auc']:.3f}; Brier: {m['brier']:.3f}"); threshold=st.slider('Review threshold',0.,1.,.5); st.dataframe(test[test.risk>=threshold].sort_values('risk',ascending=False).head(100)); st.caption('Historical evaluation queue; not a clinical decision tool.'); st.subheader('Department expense forecasting'); st.write(f"Held-out MAE: ${m['mae']:,.0f}; historical department-average baseline: ${m['baseline']:,.0f}"); dep=st.selectbox('Department',range(1,16)); st.line_chart(ev[ev.department==dep].set_index('day')[['expense','prediction']]); st.caption('Independent simulated daily expense series, not reconciled to encounter ledger; historical holdout forecast.')
else:
 st.markdown('**Enterprise architecture:** Cortex Analyst for structured analytics; Cortex Search for policies; Snowpark ML for predictive models; Cortex Agents for orchestration; Streamlit in Snowflake for presentation. This demo uses local Python equivalents only.')
 spend=st.number_input('Annual addressable expenditure ($)',min_value=0,value=100000000,step=1000000); pct=st.slider('Illustrative avoidable expense (%)',0.,5.,.5); fee=st.number_input('Annual implementation and operating cost ($)',min_value=0,value=150000); st.metric('Illustrative annual net value',f'${spend*pct/100-fee:,.0f}'); st.caption('Scenario only, not a Jackson savings estimate.')
