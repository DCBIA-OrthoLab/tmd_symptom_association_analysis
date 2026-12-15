#!/usr/bin/env python3
"""
D  Documentation-bias sensitivity analyses for the neck pain model (B1).

Concern: the muscle-vs-TMJ comparison uses only patients in whom neck pain, muscle symptoms and
TMJ pain were all documented (n = 257 of 1,323), and neck pain was documented in only 365 notes.

D0  Who has neck pain documented? Documentation rate by muscle / TMJ status, and a logistic model
    of P(neck pain documented) on muscle, TMJ pain, age, sex and overall note detail.
D1  Bounding: treat "not documented" as "absent".
      D1a  neck pain only   (frame: muscle and TMJ documented)
      D1b  all three        (frame: whole cohort)
D2  Inverse probability of documentation weighting (IPW): among patients with muscle and TMJ
    documented, documented-neck patients are weighted by 1 / P(neck documented | muscle, TMJ,
    age, sex, note detail) (stabilised). Weighted Firth model; percentile bootstrap CIs that refit
    the documentation model in every resample.

Model in every scenario = primary B1 model M1: neck ~ muscle + TMJ pain (any) + age/10 + male.
Main quantity = ratio of ORs (muscle / TMJ) = exp(beta_muscle - beta_tmj).

Usage: python documentation_bias.py --data <xlsx> --pronouns <csv> --out output [--nboot 2000]
"""
import argparse, os
import numpy as np
import pandas as pd

import tmd_analysis as T
import stats_lib as S
from revision_analyses import build, fmt_or, pfmt, SEED

COV = ['muscle', 'tmj_any', 'age10', 'male']
DOC_COV = ['muscle', 'tmj_any', 'age10', 'male', 'ndoc_other5']


def frame(df):
    d = pd.DataFrame({
        'neck': T.to_binary(df['neck_pain_present'], ''),
        'muscle': T.to_binary(df['muscle_symptoms_present'], ''),
        'tmj_any': T.to_binary(df['tmj_pain_rating'], ''),
        'age10': df['age10'], 'male': df['male'],
    })
    own = sum(d[c].notna().astype(int) for c in ['neck', 'muscle', 'tmj_any'])
    d['ndoc_other5'] = (df['n_documented'] - own) / 5.0      # note detail, excluding the 3 model variables
    d['neck_doc'] = d['neck'].notna().astype(float)
    return d


def props(s, P, label):
    """Plain proportions of neck pain by muscle and by TMJ status."""
    out = {}
    for v in ['muscle', 'tmj_any']:
        for k in (1, 0):
            g = s[s[v] == k]
            out[f'{v}={k}'] = (int(g.neck.sum()), len(g))
    P(f'     {label}: neck pain with muscle symptoms {out["muscle=1"][0]}/{out["muscle=1"][1]} '
      f'({100*out["muscle=1"][0]/out["muscle=1"][1]:.1f}%) vs without {out["muscle=0"][0]}/{out["muscle=0"][1]} '
      f'({100*out["muscle=0"][0]/out["muscle=0"][1]:.1f}%); with TMJ pain {out["tmj_any=1"][0]}/{out["tmj_any=1"][1]} '
      f'({100*out["tmj_any=1"][0]/out["tmj_any=1"][1]:.1f}%) vs without {out["tmj_any=0"][0]}/{out["tmj_any=0"][1]} '
      f'({100*out["tmj_any=0"][0]/out["tmj_any=0"][1]:.1f}%)')
    return out


def fit_m1(s, name, P, rows):
    """Unweighted Firth M1 with profile CIs + ratio-of-ORs contrast."""
    X = S.design(s, {c: s[c] for c in COV})
    tab, full = S.firth_table(X, s['neck'].values)
    c = np.zeros(X.shape[1]); c[1], c[2] = 1, -1
    b, lo, hi, p = S.firth_contrast(X.values, s['neck'].values, c)
    P(f'\n  {name}  (n = {len(s)}, neck pain present {int(s.neck.sum())})')
    for _, r in tab.iterrows():
        P(f'     {r.term:10}  OR {fmt_or(r):24}  p {pfmt(r.p)}')
    P(f'     ratio of ORs muscle/TMJ {np.exp(b):.1f} (95% CI {np.exp(lo):.1f}-{np.exp(hi):.1f}), p {pfmt(p)}')
    for _, r in tab.iterrows():
        rows.append(dict(scenario=name, n=len(s), n_neck=int(s.neck.sum()), term=r.term, OR=r.OR,
                         CI_low=r.CI_low, CI_high=r.CI_high, p=r.p, ci_method='profile penalised likelihood'))
    rows.append(dict(scenario=name, n=len(s), n_neck=int(s.neck.sum()), term='ratio muscle/TMJ',
                     OR=np.exp(b), CI_low=np.exp(lo), CI_high=np.exp(hi), p=p,
                     ci_method='profile penalised likelihood'))


def ipw_weights(fr):
    """Stabilised inverse-probability-of-documentation weights for the documented rows of fr."""
    Z = S.design(fr, {c: fr[c] for c in DOC_COV}).values
    g = S.firth_fit(Z, fr['neck_doc'].values)
    ph = 1 / (1 + np.exp(-(Z @ g['beta'])))
    doc = fr['neck_doc'].values == 1
    sw = fr['neck_doc'].mean() / ph[doc]
    return sw, g


def ipw_fit(fr):
    sw, _ = ipw_weights(fr)
    s = fr[fr.neck_doc == 1]
    X = S.design(s, {c: s[c] for c in COV}).values
    f = S.firth_fit(X, s['neck'].values, w=sw)
    return f['beta'], sw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True); ap.add_argument('--pronouns', required=True)
    ap.add_argument('--out', default='output'); ap.add_argument('--nboot', type=int, default=2000)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    df, _ = T.load_cohort(a.data, a.pronouns)
    df = build(df.reset_index(drop=True))
    d = frame(df)
    log = []
    P = lambda s: (print(s, flush=True), log.append(s))
    rows = []

    P('=' * 78); P('D  DOCUMENTATION BIAS: neck pain ~ muscle + TMJ pain + age + sex (Firth)'); P('=' * 78)
    P(f'  cohort {len(d)}; documented: neck pain {int(d.neck.notna().sum())}, muscle symptoms '
      f'{int(d.muscle.notna().sum())}, TMJ pain {int(d.tmj_any.notna().sum())}; all three {int(d[["neck","muscle","tmj_any"]].notna().all(1).sum())}')

    # ---------------------------------------------------------------- D0
    P('\n D0  How often is neck pain documented?')
    for v, lab in [('muscle', 'muscle symptoms'), ('tmj_any', 'TMJ pain')]:
        for k, kl in [(1, 'present'), (0, 'absent'), (None, 'not documented')]:
            g = d[d[v].isna()] if k is None else d[d[v] == k]
            nd = int(g.neck.notna().sum()); npos = int((g.neck == 1).sum())
            P(f'     {lab} {kl:15}: neck pain documented {nd:4d}/{len(g):4d} ({100*nd/len(g):5.1f}%)'
              f'  -> present {npos}, absent {nd-npos}')
    fr = d.dropna(subset=['muscle', 'tmj_any', 'age10', 'male']).copy()
    Z = S.design(fr, {c: fr[c] for c in DOC_COV})
    dtab, _ = S.firth_table(Z, fr['neck_doc'].values)
    P(f'   model of P(neck pain documented), patients with muscle + TMJ + age + sex known (n = {len(fr)}, '
      f'neck documented {int(fr.neck_doc.sum())}):')
    for _, r in dtab.iterrows():
        P(f'     {r.term:12}  OR {fmt_or(r):24}  p {pfmt(r.p)}')
        rows.append(dict(scenario='D0 P(neck pain documented)', n=len(fr), n_neck=int(fr.neck_doc.sum()),
                         term=r.term, OR=r.OR, CI_low=r.CI_low, CI_high=r.CI_high, p=r.p,
                         ci_method='profile penalised likelihood'))

    # ---------------------------------------------------------------- reference
    P('\n Reference = B1 primary model (complete cases)')
    cc = d.dropna(subset=['neck'] + COV)
    props(cc, P, 'complete cases')
    fit_m1(cc, 'B1 complete cases (reference)', P, rows)

    # ---------------------------------------------------------------- D1
    P('\n D1  Bounding: "not documented" treated as "absent"')
    s = fr.copy(); s['neck'] = s['neck'].fillna(0)
    props(s, P, 'D1a')
    fit_m1(s, 'D1a undocumented neck pain = absent', P, rows)
    s = d.copy()
    for c in ['neck', 'muscle', 'tmj_any']:
        s[c] = s[c].fillna(0)
    s = s.dropna(subset=['age10', 'male'])
    props(s, P, 'D1b')
    fit_m1(s, 'D1b undocumented neck, muscle and TMJ = absent', P, rows)

    # ---------------------------------------------------------------- D2
    P('\n D2  Inverse probability of documentation weighting (stabilised weights, weighted Firth)')
    beta, sw = ipw_fit(fr)
    P(f'     weights: n = {len(sw)}, mean {sw.mean():.2f}, median {np.median(sw):.2f}, '
      f'range {sw.min():.2f}-{sw.max():.2f}')
    rng = np.random.default_rng(SEED)
    B = []
    fr_r = fr.reset_index(drop=True)
    for _ in range(a.nboot):
        i = rng.integers(0, len(fr_r), len(fr_r))
        bb, _ = ipw_fit(fr_r.iloc[i])
        B.append(bb)
    B = np.array(B)
    names = ['Intercept'] + COV
    sdoc = fr[fr.neck_doc == 1]
    P(f'     (n = {len(sdoc)} documented, neck pain present {int(sdoc.neck.sum())}; '
      f'{a.nboot} bootstrap resamples, documentation model refitted each time)')
    for j, nm in enumerate(names):
        if nm == 'Intercept':
            continue
        lo, hi = np.percentile(B[:, j], [2.5, 97.5])
        P(f'     {nm:10}  OR {np.exp(beta[j]):.2f} ({np.exp(lo):.2f}-{np.exp(hi):.2f})')
        rows.append(dict(scenario='D2 IPW (documentation weighted)', n=len(sdoc), n_neck=int(sdoc.neck.sum()),
                         term=nm, OR=np.exp(beta[j]), CI_low=np.exp(lo), CI_high=np.exp(hi), p=np.nan,
                         ci_method=f'percentile bootstrap ({a.nboot})'))
    diff = B[:, 1] - B[:, 2]
    lo, hi = np.percentile(diff, [2.5, 97.5])
    P(f'     ratio of ORs muscle/TMJ {np.exp(beta[1]-beta[2]):.1f} (95% CI {np.exp(lo):.1f}-{np.exp(hi):.1f}); '
      f'resamples with ratio <= 1: {(diff <= 0).sum()}/{a.nboot}')
    rows.append(dict(scenario='D2 IPW (documentation weighted)', n=len(sdoc), n_neck=int(sdoc.neck.sum()),
                     term='ratio muscle/TMJ', OR=np.exp(beta[1] - beta[2]), CI_low=np.exp(lo), CI_high=np.exp(hi),
                     p=np.nan, ci_method=f'percentile bootstrap ({a.nboot}); ratio<=1 in {(diff <= 0).sum()}'))

    pd.DataFrame(rows).to_csv(os.path.join(a.out, 'D_documentation_bias.csv'), index=False)
    with open(os.path.join(a.out, 'results_D.txt'), 'w') as fh:
        fh.write('\n'.join(log) + '\n')


if __name__ == '__main__':
    main()
