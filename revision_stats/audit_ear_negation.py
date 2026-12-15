#!/usr/bin/env python3
"""Audit of otologic codes against the note text (blanket-negation check).

For every patient: does the note mention each ear symptom, and is there a negated
sentence naming >= 2 ear symptoms ("no earaches, tinnitus, vertigo, or hearing loss")?
Note text = input_1600/<id>.txt plus input_500/<id>_Word_text.txt when it exists
(input_1600 is truncated for many of the first ~500 notes; input_500 holds the full text).
Output: notes_ear_mentions.csv
"""
import os, re, sys
import pandas as pd
import tmd_analysis as T

ROOT = os.environ.get('TMD_ROOT', 'data')  # folder holding the private inputs (see README)
H = os.path.join(ROOT, 'tmd_audit', 'holdout', '')
D = os.path.join(ROOT, '')
PAT = {
    'tinnitus_present': r'\btinnit\w*|\bring(ing|s)?\b[^.]{0,20}\bears?\b|\bears?\b[^.]{0,15}\bring\w*|\bbuzz\w*',
    'vertigo_present': r'\bvertig\w*|\bdizz\w*|\blight-?headed\w*',
    'earache_present': r'\bear\s*-?aches?\b|\bear\s+pain|\botalgia|\bpain\s+in\s+(the|her|his)?\s*ears?|\bears?\s+hurt|\bears?\b',
    'hearing_loss_present': r'\bhearing\b|\bdeaf\w*',
}
NEG = r"\b(no|denies|deny|not|without|negative|doesn'?t|does not|never)\b"

df, _ = T.load_cohort(H + 'Table_ModelOutput_1401patients_46features.xlsx', H + 'pronoun_screen.csv')
rows = []
for _, r in df.iterrows():
    t = open(D + 'input_1600/' + r.patient_id + '.txt', errors='ignore').read()
    p5 = D + 'input_500/' + r.patient_id + '_Word_text.txt'
    if os.path.exists(p5):
        t += ' ' + open(p5, errors='ignore').read()
    t = t.replace('\n', ' ')
    d = {'id': r.patient_id, 'sex': r.sex}
    for f, p in PAT.items():
        d['m_' + f] = bool(re.search(p, t, re.I))
        d['v_' + f] = T.to_binary(pd.Series([r[f]]), '').iloc[0]
    d['blanket'] = any(sum(bool(re.search(p, s, re.I)) for p in PAT.values()) >= 2 and re.search(NEG, s, re.I)
                       for s in re.split(r'(?<=[.;])\s+', t))
    rows.append(d)
R = pd.DataFrame(rows)
R.to_csv('notes_ear_mentions.csv', index=False)
F = ['tinnitus_present', 'vertigo_present', 'earache_present']
for f in PAT:
    v, m = R['v_' + f], R['m_' + f]
    print(f'{f:22} absent {int((v == 0).sum()):4d} (no mention {int(((v == 0) & ~m).sum()):3d}) | '
          f'present {int((v == 1).sum()):4d} (no mention {int(((v == 1) & ~m).sum()):3d})')
all3 = R[[f'v_{f}' for f in F]].notna().all(1)
neg = all3 & (R[[f'v_{f}' for f in F]].sum(1) == 0)
for sx in ['F', 'M']:
    g = R.sex == sx
    print(sx, 'all3 documented', int((all3 & g).sum()), 'all-absent', int((neg & g).sum()),
          'from a blanket negation sentence', int((neg & g & R.blanket).sum()))
