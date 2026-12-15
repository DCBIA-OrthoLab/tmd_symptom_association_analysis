#!/usr/bin/env python3
"""
D4  Two-dimensional tipping-point analysis for undocumented neck pain.

Same frame and model as D3 (n = 807 with muscle symptoms, TMJ pain, age and sex documented;
Firth: neck ~ muscle + TMJ pain + age/10 + male), but the share of undocumented patients assumed
to have neck pain differs by group:
    q1 = % among undocumented patients WITH muscle symptoms   (528 patients)
    q0 = % among undocumented patients WITHOUT muscle symptoms (27 patients)
q1, q0 = 0, 5, ..., 100. Each cell: m imputations, Rubin pooling (Wald SEs, penalised information).
The diagonal q1 = q0 reproduces D3. The "like documented patients" point (q1, q0 = neck pain rate
among documented patients of the same group) is the assumption behind the complete-case analysis.

Each q1 row is appended to D4_tipping_2d.csv as soon as it finishes; a restart skips finished rows.
Outputs: D4_tipping_2d.csv, D4_tipping_2d.png/.pdf, results_D4.txt
Usage: python tipping_point_2d.py --data <xlsx> --pronouns <csv> --out output [--m 50] [--plot-only]
"""
import argparse, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

import tmd_analysis as T
import stats_lib as S
from revision_analyses import build, SEED
from documentation_bias import frame, COV

QS = list(range(0, 101, 5))


def cell(fr, X, und1, und0, q1, q0, m, seed):
    c = np.zeros(X.shape[1]); c[1], c[2] = 1, -1
    rng = np.random.default_rng(seed)
    reps = 1 if (q1 in (0, 100) and q0 in (0, 100)) else m
    E = {k: ([], []) for k in ('muscle', 'tmj', 'ratio')}
    for _ in range(reps):
        y = fr['neck'].values.copy()
        y[und1] = (rng.random(und1.sum()) < q1 / 100).astype(float)
        y[und0] = (rng.random(und0.sum()) < q0 / 100).astype(float)
        f = S.firth_fit(X, y)
        b, V = f['beta'], f['cov']
        E['muscle'][0].append(b[1]); E['muscle'][1].append(np.sqrt(V[1, 1]))
        E['tmj'][0].append(b[2]); E['tmj'][1].append(np.sqrt(V[2, 2]))
        E['ratio'][0].append(c @ b); E['ratio'][1].append(np.sqrt(c @ V @ c))
    r = dict(q_muscle=q1, q_no_muscle=q0)
    for k, (e, s) in E.items():
        if reps == 1:
            from scipy import stats as st
            qb, se = e[0], s[0]; lo, hi = qb - 1.96 * se, qb + 1.96 * se; p = 2 * st.norm.sf(abs(qb / se))
        else:
            qb, se, lo, hi, p = S.rubin(e, s)
        r.update({f'{k}_OR': np.exp(qb), f'{k}_lo': np.exp(lo), f'{k}_hi': np.exp(hi), f'{k}_p': p})
    return r


def plot(R, out, mar, n, n1, n0):
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    fig, axes = plt.subplots(1, 2, figsize=(10, 5.2), dpi=200, layout='constrained')
    xs = np.array(QS)
    for ax, k, title in [(axes[0], 'muscle', 'a  Muscle symptoms: OR for neck pain'),
                         (axes[1], 'ratio', 'b  Muscle ÷ TMJ pain: ratio of ORs')]:
        Z = R.pivot(index='q_no_muscle', columns='q_muscle', values=f'{k}_OR').values
        L = R.pivot(index='q_no_muscle', columns='q_muscle', values=f'{k}_lo').values
        im = ax.pcolormesh(np.r_[xs - 2.5, 102.5], np.r_[xs - 2.5, 102.5], Z, cmap='RdBu_r',
                           norm=LogNorm(vmin=1 / 30, vmax=30), shading='flat')
        cb = fig.colorbar(im, ax=ax, shrink=0.8, pad=0.02)
        cb.set_ticks([1/30, 0.1, 1/3, 1, 3, 10, 30]); cb.set_ticklabels(['1/30', '0.1', '1/3', '1', '3', '10', '≥30'])
        # hatch the cells where the effect is no longer significantly > 1
        ax.contourf(xs, xs, (L <= 1).astype(float), levels=[0.5, 1.5], colors='none', hatches=['////'])
        ax.contour(xs, xs, L, levels=[1], colors='black', linewidths=1.4)
        ax.plot([0, 100], [0, 100], ':', color='dimgrey', lw=1.2)
        ax.plot(*mar, marker='*', ms=15, color='gold', mec='black', mew=0.8, ls='none')
        ax.plot(0, 0, 'o', ms=8, color='white', mec='black', ls='none')
        ax.set_xlim(-2.5, 102.5); ax.set_ylim(-2.5, 102.5)
        ax.set_xticks(range(0, 101, 20)); ax.set_yticks(range(0, 101, 20))
        ax.set_xlabel(f'Undocumented WITH muscle symptoms (n = {n1}):\n% assumed to have neck pain', fontsize=8.5)
        ax.set_ylabel(f'Undocumented WITHOUT muscle symptoms (n = {n0}):\n% assumed to have neck pain', fontsize=8.5)
        ax.set_title(title, fontsize=10, loc='left')
        ax.set_aspect('equal')
    handles = [Patch(facecolor='white', edgecolor='black', hatch='////', label='not significantly > 1 (95% CI includes 1)'),
               Line2D([], [], ls=':', color='dimgrey', label='same % in both groups (1-D analysis)'),
               Line2D([], [], marker='*', ms=12, color='gold', mec='black', ls='none',
                      label=f'same rate as documented patients ({mar[0]:.0f}% / {mar[1]:.0f}%)'),
               Line2D([], [], marker='o', ms=7, color='white', mec='black', ls='none', label='all undocumented = absent')]
    fig.legend(handles=handles, loc='outside lower center', ncol=2, frameon=False, fontsize=8)
    fig.suptitle(f'Two-dimensional tipping-point analysis (n = {n})', fontsize=10.5)
    for ext in ('png', 'pdf'):
        fig.savefig(os.path.join(out, f'D4_tipping_2d.{ext}'))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True); ap.add_argument('--pronouns', required=True)
    ap.add_argument('--out', default='output'); ap.add_argument('--m', type=int, default=50)
    ap.add_argument('--plot-only', action='store_true')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    df, _ = T.load_cohort(a.data, a.pronouns)
    d = frame(build(df.reset_index(drop=True)))
    fr = d.dropna(subset=COV).reset_index(drop=True)
    und = fr['neck'].isna().values
    und1 = und & (fr.muscle == 1).values; und0 = und & (fr.muscle == 0).values
    X = S.design(fr, {c: fr[c] for c in COV}).values
    doc = fr[~und]
    mar = (100 * doc[doc.muscle == 1].neck.mean(), 100 * doc[doc.muscle == 0].neck.mean())
    csv = os.path.join(a.out, 'D4_tipping_2d.csv')

    if not a.plot_only:
        done = set(pd.read_csv(csv).q_muscle.unique()) if os.path.exists(csv) else set()
        for q1 in QS:
            if q1 in done:
                print(f'q_muscle {q1}% already done, skipped', flush=True); continue
            rows = [cell(fr, X, und1, und0, q1, q0, a.m, [SEED, q1, q0]) for q0 in QS]
            pd.DataFrame(rows).to_csv(csv, mode='a', header=not os.path.exists(csv), index=False)
            print(f'q_muscle {q1}% done', flush=True)

    R = pd.read_csv(csv).drop_duplicates(['q_muscle', 'q_no_muscle'])
    log = []
    P = lambda s: (print(s, flush=True), log.append(s))
    P('=' * 78); P('D4  2-D TIPPING POINT: separate % with neck pain for undocumented patients with / without muscle symptoms'); P('=' * 78)
    P(f'  frame n = {len(fr)}; undocumented with muscle symptoms {int(und1.sum())}, without {int(und0.sum())}; '
      f'{a.m} imputations per cell, Rubin pooling; {len(R)} cells')
    mr = cell(fr, X, und1, und0, mar[0], mar[1], a.m, [SEED, 999])
    P(f'  "like documented patients" point (q_muscle {mar[0]:.1f}%, q_no_muscle {mar[1]:.1f}%): '
      f'muscle OR {mr["muscle_OR"]:.1f} ({mr["muscle_lo"]:.1f}-{mr["muscle_hi"]:.1f}), '
      f'TMJ OR {mr["tmj_OR"]:.2f} ({mr["tmj_lo"]:.2f}-{mr["tmj_hi"]:.2f}), ratio {mr["ratio_OR"]:.1f} ({mr["ratio_lo"]:.1f}-{mr["ratio_hi"]:.1f})')
    sig_m = R.muscle_lo > 1; sig_r = R.ratio_lo > 1
    P(f'  cells where muscle OR significantly > 1: {int(sig_m.sum())}/{len(R)}; muscle OR significantly < 1: {int((R.muscle_hi < 1).sum())}')
    P(f'  cells where muscle/TMJ ratio significantly > 1: {int(sig_r.sum())}/{len(R)}; significantly < 1: {int((R.ratio_hi < 1).sum())}')
    P('  tipping point per row: highest % among undocumented WITHOUT muscle symptoms at which the muscle OR '
      'is still significantly > 1 (and the ratio)')
    P(f'  {"q_muscle":>9} | {"muscle OR sig. up to q_no_muscle":>33} | {"ratio sig. up to q_no_muscle":>29}')
    for q1 in QS:
        g = R[R.q_muscle == q1].sort_values('q_no_muscle')
        lm = g[g.muscle_lo > 1].q_no_muscle; lr = g[g.ratio_lo > 1].q_no_muscle
        P(f'  {q1:8d}% | {(str(int(lm.max())) + "%") if len(lm) else "never":>33} | {(str(int(lr.max())) + "%") if len(lr) else "never":>29}')
    with open(os.path.join(a.out, 'results_D4.txt'), 'w') as fh:
        fh.write('\n'.join(log) + '\n')
    plot(R, a.out, mar, len(fr), int(und1.sum()), int(und0.sum()))


if __name__ == '__main__':
    main()
