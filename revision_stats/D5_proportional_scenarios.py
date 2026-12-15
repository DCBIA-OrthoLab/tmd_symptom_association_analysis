import sys; sys.argv=['x']
import numpy as np, pandas as pd
import tmd_analysis as T, stats_lib as S
from revision_analyses import build, SEED
from documentation_bias import frame, COV
from tipping_point_2d import cell
import os
ROOT = os.environ.get('TMD_ROOT', 'data')  # folder holding the private inputs (see README)
H=os.path.join(ROOT, 'tmd_audit', 'holdout', '')
df,_=T.load_cohort(H+'Table_ModelOutput_1401patients_46features.xlsx',H+'pronoun_screen.csv')
d=frame(build(df.reset_index(drop=True))); fr=d.dropna(subset=COV).reset_index(drop=True)
und=fr.neck.isna().values; u1=und&(fr.muscle==1).values; u0=und&(fr.muscle==0).values
X=S.design(fr,{c:fr[c] for c in COV}).values; doc=fr[~und]
r1=100*doc[doc.muscle==1].neck.mean(); r0=100*doc[doc.muscle==0].neck.mean()
print(f'documented rates: muscle+ {r1:.1f}%  muscle- {r0:.1f}%')
rows=[]
for f in [0, .25, .5, .75, 1.0]:
    r=cell(fr,X,u1,u0,f*r1,f*r0,100,[SEED,int(f*100),7])
    print(f'{int(f*100):3d}% of documented rate ({f*r1:.1f}% / {f*r0:.1f}%): muscle OR {r["muscle_OR"]:.1f} ({r["muscle_lo"]:.1f}-{r["muscle_hi"]:.1f}) p {r["muscle_p"]:.2g} | TMJ OR {r["tmj_OR"]:.2f} ({r["tmj_lo"]:.2f}-{r["tmj_hi"]:.2f}) | ratio {r["ratio_OR"]:.1f} ({r["ratio_lo"]:.1f}-{r["ratio_hi"]:.1f})')
    r['fraction_of_documented_rate']=f; rows.append(r)
pd.DataFrame(rows).to_csv('output/D5_proportional_scenarios.csv',index=False)
