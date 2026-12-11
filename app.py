import streamlit as st
import pandas as pd
import plotly.express as px
import joblib
import core as c
from workflow import workflow
st.set_page_config(page_title='Campus Placement AI',layout='wide')
st.title('Campus Placement AI')
st.caption('SQL analytics · Placement prediction · Local LLM · Automated LangGraph workflow')
if c.read().empty:
    with st.spinner('First run: validating historical data and training models...'):
        workflow.invoke({'raw':pd.read_csv(c.ROOT/'data/initial.csv',dtype={'student_id':str})})
d=c.read();page=st.sidebar.radio('Navigation',['Dashboard','Daily upload','Student records','Placement analytics','Salary analytics','Prediction','AI assistant','Model performance','Agent activity','Reports'])
if page=='Dashboard':
    s=c.summary(d);cols=st.columns(5)
    for col,(k,v) in zip(cols,list(s.items())[:5]):col.metric(k.replace('_',' ').title(),str(v)+('%' if k=='placement_rate' else ''))
    st.caption('Placement rate excludes pending outcomes.')
    st.plotly_chart(px.pie(names=['Placed','Not placed','Pending'],values=[s['placed'],s['unplaced'],s['pending']]),use_container_width=True)
    st.plotly_chart(px.bar(c.grouped(d,'branch'),x='branch',y='placement_rate',hover_data=['known_students']),use_container_width=True)
    hist=c.table('snapshots');st.plotly_chart(px.line(hist,x='time',y=['total','placed','unplaced','pending'],markers=True,title='Upload history (not historical placement dates)'),use_container_width=True)
elif page=='Daily upload':
    from io import BytesIO
    st.info('New IDs need all 15 prediction features. Existing IDs can update only changed fields. Blank cells preserve old values. Choose Pending explicitly for unknown outcomes.')
    st.caption('Initial dataset names are fictional demonstration names. Use authorized student data only.')
    def process(raw):
        try:
            with st.spinner('Agents validating, updating SQL, predicting and generating reports...'):
                result=workflow.invoke({'raw':raw.reset_index(drop=True)})
            st.write(f"Accepted: {len(result['rows'])}; rejected: {len(result['errors'])}")
            if result['rows']:st.success(result.get('message','Records processed.'))
            if result['errors']:
                e=pd.DataFrame(result['errors']);st.dataframe(e);st.download_button('Download rejected rows',e.to_csv(index=False),'errors.csv')
            st.json(c.summary(c.read()))
        except Exception as e:c.log('Entry failure',e);st.error(str(e))
    template=pd.DataFrame(columns=c.COLS)
    buf=BytesIO();template.to_excel(buf,index=False)
    st.download_button('Download Excel template',buf.getvalue(),'upload_template.xlsx')
    st.download_button('Download CSV template',template.to_csv(index=False),'upload_template.csv')
    mode=st.radio('Entry method',['Single student form','Excel-style table','CSV / Excel file'],horizontal=True)
    if mode=='Single student form':
        sid=st.text_input('Student ID (new or existing)').strip()
        old=d[d.student_id==sid]
        prior=old.iloc[0].to_dict() if len(old) else {}
        st.caption('Updating existing student' if prior else 'Adding new student')
        with st.form('entry_'+sid):
            vals={'student_id':sid};cols=st.columns(3)
            for i,k in enumerate(['student_name']+c.FEATURES+['placed','company_type','job_role','salary_lpa']):
                with cols[i%3]:
                    v=prior.get(k);v=None if pd.isna(v) else v
                    label=k.replace('_',' ').title()
                    if k=='placed':
                        opts=['Pending','Placed','Not Placed'];vals[k]=st.selectbox('Actual placement status',opts,index=0 if v is None else 1 if v==1 else 2)
                    elif k in c.NUM:
                        lo,hi=c.BOUNDS[k];vals[k]=st.number_input(label,min_value=float(lo),max_value=float(hi),value=None if v is None else float(v),step=1. if k in c.INTS else .1)
                    elif k=='salary_lpa':vals[k]=st.number_input('Salary (LPA; only if placed)',min_value=0.,value=None if v is None else float(v))
                    else:vals[k]=st.text_input(label,value='' if v is None else str(v))
            if st.form_submit_button('Save and process automatically'):
                if vals['placed']!='Placed':vals['salary_lpa']=None
                process(pd.DataFrame([vals]))
    elif mode=='Excel-style table':
        st.caption('Add rows with the + control. Enter existing IDs for partial updates. Leave unused cells blank.')
        grid=pd.DataFrame([{k:None for k in c.COLS}],dtype=object)
        cfg={k:st.column_config.TextColumn(k) for k in c.COLS}
        cfg['placed']=st.column_config.SelectboxColumn('Actual status',options=['Pending','Placed','Not Placed'])
        edited=st.data_editor(grid,num_rows='dynamic',column_config=cfg,use_container_width=True,key='daily_grid')
        if st.button('Save table and process automatically'):
            raw=edited.replace(r'^\s*$',None,regex=True).dropna(how='all')
            if raw.empty:st.warning('Enter at least one row.')
            else:process(raw)
    else:
        f=st.file_uploader('Upload CSV or Excel',type=['csv','xlsx'])
        if f and st.button('Process upload',type='primary'):
            try:process(pd.read_csv(f,dtype=str) if f.name.lower().endswith('.csv') else pd.read_excel(f,dtype=str))
            except Exception as e:st.error(str(e))
elif page=='Student records':
    q=st.text_input('Search by student ID or name');st.dataframe(d[d.student_id.str.contains(q,case=False,regex=False)|d.student_name.fillna('').str.contains(q,case=False,regex=False)],use_container_width=True)
elif page in ['Placement analytics','Salary analytics']:
    branches=st.multiselect('Branches',sorted(d.branch.unique()),default=sorted(d.branch.unique()));r=st.slider('CGPA range',0.,10.,(0.,10.));f=d[d.branch.isin(branches)&d.cgpa.between(*r)];k=f[f.placed.notna()].copy();k['status']=k.placed.map({0:'Not placed',1:'Placed'})
    if page=='Placement analytics':
        for field in ['branch','internships','projects','python_skill','dsa_skill','ml_skill','web_dev_skill','backlogs','college_tier','skill_score']:
            st.plotly_chart(px.bar(c.grouped(f,field),x=field,y='placement_rate',hover_data=['known_students'],title=field+' vs placement rate'),use_container_width=True)
        for field in ['cgpa','coding_score','communication_score','aptitude_score','resume_score']:
            st.plotly_chart(px.box(k,x='status',y=field,title=field+' by actual outcome'),use_container_width=True)
        st.plotly_chart(px.imshow(k[c.NUM+['placed']].corr(),zmin=-1,zmax=1,color_continuous_scale='RdBu_r',title='Correlation (not causation)'),use_container_width=True)
    else:
        st.warning('Salary unit and dataset authenticity are not independently verified. Only positive salaries of placed students are included.')
        s=f[(f.placed==1)&(f.salary_lpa>0)];st.write(s.salary_lpa.describe());st.plotly_chart(px.histogram(s,x='salary_lpa'),use_container_width=True);st.plotly_chart(px.box(s,x='branch',y='salary_lpa'),use_container_width=True);st.plotly_chart(px.scatter(s,x='cgpa',y='salary_lpa',color='branch'),use_container_width=True);st.dataframe(s.groupby('branch').salary_lpa.agg(['count','mean','min','max']))
elif page=='Prediction':
    st.caption('Scores are model estimates, not guaranteed outcomes. Never use them to exclude students.')
    p=c.predictions(d);st.dataframe(p);st.download_button('Download pending predictions',p.to_csv(index=False),'predictions.csv')
    if c.MODEL.exists():
        with st.form('predict'):
            vals={};cols=st.columns(3)
            for i,k in enumerate(c.FEATURES):
                with cols[i%3]:
                    if k=='branch':vals[k]=st.selectbox(k,sorted(d.branch.unique()))
                    else:
                        lo,hi=c.BOUNDS[k];v=float(d[k].median());vals[k]=st.number_input(k,float(lo),float(hi),float(round(v) if k in c.INTS else v),step=1. if k in c.INTS else .1)
            if st.form_submit_button('Predict'):
                if any(vals[k]%1 for k in c.INTS):st.error('Integer fields must be whole numbers.')
                else:
                    m=joblib.load(c.MODEL)['model'];x=pd.DataFrame([vals]);st.metric('Placement model score',f'{m.predict_proba(x)[0,1]:.1%}');st.write('Likely placed' if m.predict(x)[0] else 'Less likely placed')
elif page=='AI assistant':
    from assistant import answer
    st.caption('Local Qwen model downloads on first use. Restricted tools only; no arbitrary SQL. Answers cover supported analytics and student lookup.')
    use=st.checkbox('Use Hugging Face LLM',True);q=st.text_input('Ask a question','Which branch has the highest placement rate?')
    if st.button('Ask'):
        with st.spinner('Selecting database tool...'):label,result=answer(q,use)
        st.write(label);st.write(result)
elif page=='Model performance':
    if c.MODEL.exists():
        b=joblib.load(c.MODEL);st.write('Selected model:',b['winner']);st.write('Train / holdout:',b['train_count'],b['test_count']);st.dataframe(pd.DataFrame(b['metrics']).T.drop(columns='confusion'));st.write('Confusion matrix (rows actual 0/1, columns predicted 0/1)',b['metrics'][b['winner']]['confusion']);st.caption('Selection uses validation balanced accuracy; holdout metrics are internal, not external validation.')
        from sklearn.inspection import permutation_importance
        if st.button('Calculate feature importance'):
            import hashlib
            h=d[d.placed.notna()];h=h[h.student_id.map(lambda s:int(hashlib.sha256(str(s).encode()).hexdigest()[:8],16)%5==0)].sample(n=min(500,sum(h.student_id.map(lambda s:int(hashlib.sha256(str(s).encode()).hexdigest()[:8],16)%5==0))),random_state=42)
            if len(h):
                v=permutation_importance(b['model'],h[c.FEATURES],h.placed.astype(int),scoring='balanced_accuracy',n_repeats=3,random_state=42);st.plotly_chart(px.bar(x=v.importances_mean,y=c.FEATURES,orientation='h',title='Permutation importance (association, not causation)'))
    else:st.warning('No trained model yet.')
elif page=='Agent activity':st.dataframe(c.table('activity').iloc[::-1],use_container_width=True)
elif page=='Reports':
    for name in ['latest_report.json','branch_report.csv','predictions.csv']:
        p=c.DATA/name
        if p.exists():st.download_button('Download '+name,p.read_bytes(),name)
    st.download_button('Export student records',d.to_csv(index=False),'students.csv')
