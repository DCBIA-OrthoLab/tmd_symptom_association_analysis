"""Per-feature extraction accuracy (2026-11-25).
Reference: ../../output_1600_raw/<id>.txt (assumed expert annotation - CONFIRM).
Model: ../holdout/Table_ModelOutput_1401patients_46features.xlsx (the table the paper analyses).
Held-out set = ids in ../../pred_1600_raw (280 test-split predictions).
Positive = 'true' (binary), TMJ pain rating >=1, clicking/crepitus = any side documented. 'unknown' = not recorded.
"""
import pandas as pd,os,re,csv
from collections import Counter
import os
R = os.path.join(os.environ.get('TMD_ROOT', 'data'), '')
TRUE={'true','yes','1','trhe'}; FALSE={'false','fa;se','fasle','flase','no','0'}
df=pd.read_excel(os.path.join(R, 'tmd_audit', 'holdout', 'Table_ModelOutput_1401patients_46features.xlsx')).set_index('patient_id')
def load(p):
    d={}
    for l in open(p,errors='ignore'):
        if ':' in l: k,v=l.split(':',1); d[k.strip()]=v.strip().lower()
    return d
def norm(v):
    v=str(v).strip().lower(); return 'unknown' if v in('nan','','none') else re.sub(r'\.0$','',v)
binv=lambda v: 1 if v in TRUE else (0 if v in FALSE else None)
def rating_any(v):
    try: return int(float(re.findall(r'[\d.]+',v)[0])>=1)
    except: return None
side=lambda v: None if v=='unknown' else 1
feats=[('Neck pain','neck_pain_present',binv),('Muscle symptoms','muscle_symptoms_present',binv),
 ('TMJ pain (score >=1)','tmj_pain_rating',rating_any),('Tinnitus','tinnitus_present',binv),
 ('Vertigo','vertigo_present',binv),('Earache','earache_present',binv),('Hearing loss','hearing_loss_present',binv),
 ('Jaw clicking (documented)','jaw_clicking',side),('Jaw crepitus (documented)','jaw_crepitus',side)]
def kappa(a,b):
    n=len(a); po=sum(x==y for x,y in zip(a,b))/n; ca,cb=Counter(a),Counter(b)
    pe=sum(ca[l]*cb[l] for l in set(a)|set(b))/n/n; return (po-pe)/(1-pe)
def run(ids):
    out=[]
    for name,k,fn in feats:
        G=[fn(load(f'{R}output_1600_raw/{i}.txt').get(k,'unknown')) for i in ids]
        P=[fn(norm(df.loc[i,k])) for i in ids]
        tp=sum(g==1 and p==1 for g,p in zip(G,P)); fp=sum(g!=1 and p==1 for g,p in zip(G,P)); fn_=sum(g==1 and p!=1 for g,p in zip(G,P))
        pr=tp/(tp+fp); rc=tp/(tp+fn_)
        both=[(g,p) for g,p in zip(G,P) if g is not None and p is not None]
        out.append([name,len(ids),sum(g==1 for g in G),tp,fp,fn_,round(pr,2),round(rc,2),round(2*pr*rc/(pr+rc),2),
            round(100*sum((g is None)==(p is None) for g,p in zip(G,P))/len(G),1),len(both),
            round(100*sum(g==p for g,p in both)/len(both),1),round(kappa([str(x) for x in G],[str(x) for x in P]),2)])
    return out
held={re.match(r'(B\d+)',f).group(1) for f in os.listdir(R+'pred_1600_raw')}
ok=lambda i: os.path.exists(f'{R}output_1600_raw/{i}.txt')
hdr=['Feature','n notes','Reference positive','TP','FP','FN','Precision','Recall','F1','Recorded/not-recorded agreement %','n both recorded','Value agreement when both recorded %','Cohen kappa']
for nm,ids in [('heldout_278.csv',sorted(i for i in held if i in df.index and ok(i))),('all_1394_incl_training.csv',sorted(i for i in df.index if ok(i)))]:
    with open(nm,'w') as f: w=csv.writer(f); w.writerow(hdr); w.writerows(run(ids))
    print(nm,'written')
