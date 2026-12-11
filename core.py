from pathlib import Path
import sqlite3, json, datetime, hashlib
import pandas as pd
import numpy as np
import joblib
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, balanced_accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
from sklearn.dummy import DummyClassifier
ROOT=Path(__file__).resolve().parent
DATA=ROOT/'runtime'; DATA.mkdir(exist_ok=True)
DB=DATA/'placement.db'; MODEL=DATA/'model.joblib'
FEATURES=['cgpa','branch','college_tier','python_skill','dsa_skill','ml_skill','web_dev_skill','coding_score','communication_score','aptitude_score','internships','projects','backlogs','resume_score','skill_score']
COLS=['student_id']+FEATURES+['placed','company_type','job_role','salary_lpa','student_name']
NUM=[c for c in FEATURES if c!='branch']
BOUNDS={'cgpa':(0,10),'college_tier':(1,3),'coding_score':(0,100),'communication_score':(0,10),'aptitude_score':(0,100),'resume_score':(0,200),'skill_score':(0,4),**{c:(0,1) for c in ['python_skill','dsa_skill','ml_skill','web_dev_skill']},**{c:(0,1000) for c in ['internships','projects','backlogs']}}
INTS=['college_tier','python_skill','dsa_skill','ml_skill','web_dev_skill','internships','projects','backlogs','skill_score']
def connect():
    con=sqlite3.connect(DB,timeout=30)
    con.execute('CREATE TABLE IF NOT EXISTS students ('+','.join(f'"{c}" '+('TEXT PRIMARY KEY' if c=='student_id' else 'TEXT' if c in ['branch','company_type','job_role','student_name'] else 'REAL') for c in COLS)+', updated_at TEXT)')
    con.execute('CREATE TABLE IF NOT EXISTS activity (time TEXT, task TEXT, detail TEXT)')
    con.execute('CREATE TABLE IF NOT EXISTS snapshots (time TEXT, total INTEGER, placed INTEGER, unplaced INTEGER, pending INTEGER)')
    return con

def log(task,detail):
    with connect() as c:c.execute('INSERT INTO activity VALUES (?,?,?)',(now(),task,str(detail)))
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def read():
    with connect() as c:return pd.read_sql_query('SELECT * FROM students',c)
def table(name):
    assert name in ['activity','snapshots']
    with connect() as c:return pd.read_sql_query('SELECT * FROM '+name,c)
def missing(v):return pd.isna(v) or str(v).strip()==''
def validate(raw):
    raw=raw.copy();raw.columns=raw.columns.str.strip().str.lower()
    if 'student_id' not in raw:raise ValueError('student_id is required')
    if raw.columns.duplicated().any():raise ValueError('Duplicate column names')
    unknown=set(raw.columns)-set(COLS)
    if unknown:raise ValueError(f'Unknown columns: {sorted(unknown)}')
    old=read().set_index('student_id').to_dict('index'); good=[]; errors=[]; seen=set()
    for i,r in raw.iterrows():
        try:
            if missing(r.student_id):raise ValueError('Missing student ID')
            sid=str(r.student_id).strip()
            if sid in seen:raise ValueError('Duplicate ID in upload')
            seen.add(sid); prior=old.get(sid,{})
            d={c:prior.get(c) for c in COLS};d['student_id']=sid
            for c,v in r.items():
                if not missing(v):d[c]=v
            for c in NUM:
                if missing(d[c]):raise ValueError('Missing '+c)
                v=float(d[c]);lo,hi=BOUNDS[c]
                if not np.isfinite(v) or not lo<=v<=hi or (c in INTS and v%1):raise ValueError('Invalid '+c)
                d[c]=v
            if missing(d['branch']):raise ValueError('Missing branch')
            d['branch']=str(d['branch']).strip()
            v=d['placed']; s=str(v).strip().lower()
            if missing(v) or s in ['pending','unknown']:d['placed']=None
            elif s in ['1','1.0','yes','placed','true']:d['placed']=1
            elif s in ['0','0.0','no','not placed','false']:d['placed']=0
            else:raise ValueError('Invalid placement status')
            sal=d['salary_lpa'];d['salary_lpa']=None if missing(sal) else float(sal)
            if d['salary_lpa'] is not None and (not np.isfinite(d['salary_lpa']) or d['salary_lpa']<0):raise ValueError('Invalid salary')
            if d['placed']!=1:
                if 'salary_lpa' in r and not missing(r['salary_lpa']) and float(r['salary_lpa'])>0:raise ValueError('Salary without placement')
                d.update(salary_lpa=0 if d['placed']==0 else None,company_type=None,job_role=None)
            for c in ['company_type','job_role','student_name']:
                d[c]=None if missing(d[c]) else str(d[c])
            good.append(d)
        except (ValueError,TypeError,OverflowError) as e:errors.append({'row':int(i)+2,'student_id':str(r.get('student_id','')),'error':str(e)})
    return good,errors

def upsert(rows):
    with connect() as c:
        c.executemany('INSERT INTO students ('+','.join(COLS)+',updated_at) VALUES ('+','.join('?' for _ in range(len(COLS)+1))+') ON CONFLICT(student_id) DO UPDATE SET '+','.join(f'{k}=excluded.{k}' for k in COLS[1:]+['updated_at']),[tuple(r[k] for k in COLS)+(now(),) for r in rows])
def fingerprint(d):return hashlib.sha256(d.sort_values('student_id')[['student_id']+FEATURES+['placed']].to_csv(index=False).encode()).hexdigest()
def train(d):
    d=d[d.placed.notna()].copy(); y=d.placed.astype(int)
    if len(d)<50 or y.value_counts().min()<10 or y.nunique()!=2:raise ValueError('Need at least 50 labelled rows and 10 of each class')
    # fixed ID-based holdout; new rows can enter train or holdout independently
    test=d.student_id.map(lambda s:int(hashlib.sha256(str(s).encode()).hexdigest()[:8],16)%5==0)
    a,b=d[~test],d[test]
    if min(a.placed.nunique(),b.placed.nunique())<2:raise ValueError('Both classes required in train and test')
    x=a[FEATURES];yt=a.placed.astype(int);z=b[FEATURES];yv=b.placed.astype(int)
    def prep():return ColumnTransformer([('numeric',StandardScaler(),NUM),('branch',OneHotEncoder(handle_unknown='ignore',sparse_output=False),['branch'])])
    candidates={'Logistic regression':LogisticRegression(max_iter=1000,class_weight='balanced'),'Random forest':RandomForestClassifier(n_estimators=120,min_samples_leaf=3,class_weight='balanced',random_state=42,n_jobs=2),'Gradient boosting':GradientBoostingClassifier(random_state=42),'Majority baseline':DummyClassifier(strategy='most_frequent')}
    # select using validation split within training data, report untouched holdout
    xa,xv,ya,yval=train_test_split(x,yt,test_size=.25,stratify=yt,random_state=42)
    scores={}; fitted={}
    for name,est in candidates.items():
        p=make_pipeline(prep(),est);p.fit(xa,ya);scores[name]=balanced_accuracy_score(yval,p.predict(xv));p.fit(x,yt);fitted[name]=p
    winner=max([k for k in scores if k!='Majority baseline'],key=scores.get)
    def metrics(p):
        pred=p.predict(z);prob=p.predict_proba(z)[:,1]
        return dict(accuracy=accuracy_score(yv,pred),balanced_accuracy=balanced_accuracy_score(yv,pred),precision=precision_score(yv,pred,zero_division=0),recall=recall_score(yv,pred,zero_division=0),recall_not_placed=recall_score(yv,pred,pos_label=0,zero_division=0),f1=f1_score(yv,pred,zero_division=0),roc_auc=roc_auc_score(yv,prob),confusion=confusion_matrix(yv,pred,labels=[0,1]).tolist())
    result={k:metrics(p) for k,p in fitted.items()}; chosen=fitted[winner]
    if MODEL.exists():
        old=joblib.load(MODEL); oldscore=metrics(old['model'])['balanced_accuracy']
        if result[winner]['balanced_accuracy']+0.01<oldscore:
            log('Training','Candidate rejected; existing model retained');return
    bundle=dict(model=chosen,winner=winner,metrics=result,validation=scores,train_count=len(a),test_count=len(b),fingerprint=fingerprint(d),label_count=len(d),trained_at=now())
    tmp=MODEL.with_suffix('.tmp');joblib.dump(bundle,tmp);tmp.replace(MODEL);log('Training',winner)
def needs_training(d):
    if not MODEL.exists():return True
    b=joblib.load(MODEL); labelled=d[d.placed.notna()]
    return fingerprint(labelled)!=b['fingerprint'] and (abs(len(labelled)-b['label_count'])>=25 or (datetime.datetime.now(datetime.timezone.utc)-datetime.datetime.fromisoformat(b['trained_at'])).days>=7)
def predictions(d):
    p=d[d.placed.isna()].copy()
    if MODEL.exists() and len(p):
        m=joblib.load(MODEL)['model'];p['placement_score']=m.predict_proba(p[FEATURES])[:,1];p['predicted_placed']=m.predict(p[FEATURES])
    return p

def summary(d):
    known=d[d.placed.notna()];placed=d[d.placed==1];sal=placed.loc[placed.salary_lpa>0,'salary_lpa']
    return {'total':len(d),'placed':len(placed),'unplaced':int((d.placed==0).sum()),'pending':int(d.placed.isna().sum()),'placement_rate':round(100*len(placed)/len(known),2) if len(known) else None,'average_salary_lpa':round(sal.mean(),2) if len(sal) else None}
def grouped(d,col):
    k=d[d.placed.notna()];g=k.groupby(col,dropna=False).placed.agg(['count','sum','mean']).reset_index();g['placement_rate']=100*g.pop('mean');return g.rename(columns={'sum':'placed','count':'known_students'})
def report(d):
    s=summary(d)
    with connect() as c:c.execute('INSERT INTO snapshots VALUES (?,?,?,?,?)',(now(),s['total'],s['placed'],s['unplaced'],s['pending']))
    (DATA/'latest_report.json').write_text(json.dumps(s,indent=2));grouped(d,'branch').to_csv(DATA/'branch_report.csv',index=False);predictions(d).to_csv(DATA/'predictions.csv',index=False)
    log('Reports','Updated summary, branch analysis and pending predictions')
