#!/usr/bin/env python3
"""
D3  Tipping-point sensitivity analysis for undocumented neck pain.

Frame: patients with muscle symptoms, TMJ pain, age and sex documented (n = 807); neck pain is
documented in 252 of them. For q = 0%, 5%, ..., 100%, each patient with undocumented neck pain is
set to "present" with probability q (same q for everyone), otherwise "absent". Every q is repeated
m times (multiple imputation); the primary B1 model (Firth: neck ~ muscle + TMJ pain + age/10 + male)
is fitted to each completed data set and pooled with Rubin's rules (Wald SEs from the penalised
information matrix). q = 0% equals scenario D1a.

Outputs: D3_tipping_point.csv, D3_tipping_point.png/.pdf, results_D3.txt
Usage: python tipping_point.py --data <xlsx> --pronouns <csv> --out output [--m 50]
"""
import argparse, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import tmd_analysis as T
import stats_lib as S
from revision_analyses import build, SEED
from documentation_bias import frame, COV

QS = np.arange(0, 101, 5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True); ap.add_argument('--pronouns', required=True)
    ap.add_argument('--out', default='output'); ap.add_argument('--m', type=int, default=50)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    df, _ = T.load_cohort(a.data, a.pronouns)
    d = frame(build(df.reset_index(drop=True)))
    fr = d.dropna(subset=COV).reset_index(drop=True)
    und = fr['neck'].isna().values
    X = S.design(fr, {c: fr[c] for c in COV}).values
    c = np.zeros(X.shape[1]); c[1], c[2] = 1, -1
    rng = np.random.default_rng(SEED)
    log = []
    P = lambda s: (print(s, flush=True), log.append(s))
    P('=' * 78); P('D3  TIPPING POINT: share of undocumented patients assumed to have neck pain'); P('=' * 78)
    P(f'  frame n = {len(fr)}; neck pain documented {int((~und).sum())} (present {int((fr.neck == 1).sum())}), '
      f'undocumented {int(und.sum())}: with muscle symptoms {int((und & (fr.muscle == 1)).sum())}, '
      f'without {int((und & (fr.muscle == 0)).sum())}; {a.m} imputations per step, Rubin pooling')
    P(f'  {"q":>4} | {"neck %: muscle+ vs muscle-":28} | {"muscle OR (95% CI)":24} | {"TMJ OR (95% CI)":22} | {"muscle/TMJ ratio (95% CI)":26} | p ratio')
    rows = []
    for q in QS:
        est = {k: ([], []) for k in ('muscle', 'tmj', 'ratio')}
        pm, p0 = [], []
        reps = 1 if q in (0, 100) else a.m
        for _ in range(reps):
            y = fr['neck'].values.copy()
            y[und] = (rng.random(und.sum()) < q / 100).astype(float)
            f = S.firth_fit(X, y)
            b, V = f['beta'], f['cov']
            est['muscle'][0].append(b[1]); est['muscle'][1].append(np.sqrt(V[1, 1]))
            est['tmj'][0].append(b[2]); est['tmj'][1].append(np.sqrt(V[2, 2]))
            est['ratio'][0].append(c @ b); est['ratio'][1].append(np.sqrt(c @ V @ c))
            pm.append(y[fr.muscle == 1].mean()); p0.append(y[fr.muscle == 0].mean())
        r = dict(q=int(q), neck_pct_muscle=100 * np.mean(pm), neck_pct_no_muscle=100 * np.mean(p0))
        for k, (e, s) in est.items():
            if reps == 1:
                from scipy import stats as st
                qb, se = e[0], s[0]; lo, hi = qb - 1.96 * se, qb + 1.96 * se; p = 2 * st.norm.sf(abs(qb / se))
            else:
                qb, se, lo, hi, p = S.rubin(e, s)
            r.update({f'{k}_OR': np.exp(qb), f'{k}_lo': np.exp(lo), f'{k}_hi': np.exp(hi), f'{k}_p': p})
        rows.append(r)
        P(f'  {q:3d}% | {r["neck_pct_muscle"]:5.1f}% vs {r["neck_pct_no_muscle"]:5.1f}%{"":11} | '
          f'{r["muscle_OR"]:6.2f} ({r["muscle_lo"]:.2f}-{r["muscle_hi"]:.2f}){"":3} | '
          f'{r["tmj_OR"]:5.2f} ({r["tmj_lo"]:.2f}-{r["tmj_hi"]:.2f}){"":2} | '
          f'{r["ratio_OR"]:6.2f} ({r["ratio_lo"]:.2f}-{r["ratio_hi"]:.2f}){"":4} | {r["ratio_p"]:.2g}')
    R = pd.DataFrame(rows)
    R.to_csv(os.path.join(a.out, 'D3_tipping_point.csv'), index=False)
    P('  (q = 0% and 100% have no randomness: single fit, Wald CI. Other rows: Rubin-pooled Wald CIs,'
      ' so q = 0% differs slightly from the profile CI reported in D1a.)')

    # ------------------------------------------------------------------ figure
    fig, ax = plt.subplots(figsize=(7, 4.2), dpi=200)
    for k, lab, col in [('muscle', 'Muscle symptoms', '#2f6fd0'), ('tmj', 'TMJ pain', '#c2524a'),
                        ('ratio', 'Muscle ÷ TMJ (ratio of ORs)', '#555555')]:
        ls = '--' if k == 'ratio' else '-'
        ax.plot(R.q, R[f'{k}_OR'], ls, color=col, lw=2, label=lab)
        if k != 'ratio':
            ax.fill_between(R.q, R[f'{k}_lo'], R[f'{k}_hi'], color=col, alpha=0.15, lw=0)
    ax.axhline(1, color='black', lw=0.8)
    ax.set_yscale('log')
    ax.set_xlabel('Undocumented patients assumed to have neck pain (%)')
    ax.set_ylabel('Odds ratio for neck pain (log scale)')
    ax.set_xlim(0, 100)
    ax.legend(frameon=False, fontsize=9)
    ax.spines[['top', 'right']].set_visible(False)
    ax.set_title(f'Tipping-point analysis (n = {len(fr)}; {int(und.sum())} with neck pain undocumented)', fontsize=10)
    fig.tight_layout()
    for ext in ('png', 'pdf'):
        fig.savefig(os.path.join(a.out, f'D3_tipping_point.{ext}'))
    with open(os.path.join(a.out, 'results_D3.txt'), 'w') as fh:
        fh.write('\n'.join(log) + '\n')


if __name__ == '__main__':
    main()
