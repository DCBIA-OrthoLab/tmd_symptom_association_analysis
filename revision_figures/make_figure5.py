#!/usr/bin/env python3
"""
Figure 4 at Nature Communications print size (180 mm wide, 5-7 pt text).

Sex/age distribution of symptoms and severity, sex differences in otologic
coupling, and sex-stratified association structure. Every value is read from
tmd_audit/results (Supplementary Tables S2/S3, sex_interaction_all_pairs.csv)
or recomputed with functions in tmd_audit/tmd_analysis.py (the sex-stratified
Cramer's V matrices in panel f, and the Wald CIs in panel e, are not written
to a results file and are computed here directly from T.association_matrix /
T.odds_ratio on the same cohort object main() builds).

    python make_figure4.py
"""
import os, re, sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import figstyle as S
import tmd_analysis as T

MM = S.MM
ORANGE, BLUE, DARK, GREY = S.ORANGE, S.BLUE, S.DARK, S.GREY
NOTE = S.NOTE

# ---------------------------------------------------------------- data
s2 = pd.read_csv(os.path.join(S.RES, 'supplementary_S3_by_age.csv')).set_index('feature')
s3 = pd.read_csv(os.path.join(S.RES, 'supplementary_S2_by_sex.csv')).set_index('feature')
inter = pd.read_csv(os.path.join(S.RES, 'sex_interaction_all_pairs.csv'))

df, meta = T.load_cohort(os.path.join(S.DATA, 'Table_ModelOutput_1401patients_46features.xlsx'),
                          os.path.join(S.DATA, 'pronoun_screen.csv'))

PCT_RE = re.compile(r'([\d.]+)%\s*\((\d+)\)')
MED_RE = re.compile(r'([\d.]+)\s*\[([\d.]+)-([\d.]+)\]\s*\((\d+)\)')


def pct(cell):
    m = PCT_RE.match(cell)
    return float(m.group(1)), int(m.group(2))


def med(cell):
    m = MED_RE.match(cell)
    return float(m.group(1)), float(m.group(2)), float(m.group(3)), int(m.group(4))


def sig_stars(p):
    if p < 0.0001:
        return '****'
    if p < 0.001:
        return '***'
    if p < 0.01:
        return '**'
    if p < 0.05:
        return '*'
    return 'ns'


def fmt_p(p):
    return 'p < 0.0001' if p < 0.0001 else f'p = {p:.4f}'


BIN_FEATS = ['neck_pain_present', 'muscle_symptoms_present', 'earache_present',
             'vertigo_present', 'tinnitus_present', 'hearing_loss_present',
             'sleep_apnea_diagnosed']
# JHP revision (2026-12-11): airway obstruction removed (recorded present in 94% of documented notes,
# a routinely recorded examination field); sleep_apnea_diagnosed = any sleep complaint -> 'Sleep disorder'
BIN_FEATS_AGE = BIN_FEATS[:6]   # sleep disorder is ns by age; dropped for space, as in the submitted panel
ORD_FEATS = ['tmj_pain_rating', 'headache_intensity', 'disability_rating',
             'diet_score', 'jaw_function_score', 'average_daily_pain_intensity']

# short, single-line display labels so long feature names fit the panel
# width at >=5.5 pt without wrapping (content still comes from S.pretty)
SHORT = {
    'sleep_apnea_diagnosed': 'Sleep disorder',
    'average_daily_pain_intensity': 'Average daily pain',
}
# two-line, horizontal wraps for the crowded x-axes of b and d (no rotation,
# so nothing to collide edge-to-edge)
WRAP2 = {
    'tmj_pain_rating': 'TMJ pain\nrating', 'headache_intensity': 'Headache\nintensity',
    'disability_rating': 'Disability\nrating', 'jaw_function_score': 'Jaw\nfunction\nscore',
    'average_daily_pain_intensity': 'Average\ndaily pain', 'diet_score': 'Diet\nscore',
    'muscle_symptoms_present': 'Muscle\nsymptoms', 'hearing_loss_present': 'Hearing\nloss',
    'neck_pain_present': 'Neck\npain', 'earache_present': 'Earache', 'vertigo_present': 'Vertigo',
    'tinnitus_present': 'Tinnitus',
}


def lbl(f):
    return SHORT.get(f, S.pretty(f))


def wlbl(f):
    return WRAP2.get(f, S.pretty(f))

# ---- panel f: sex-stratified 11x11 Cramer's V matrices (not in a results
# file; recomputed here with T.association_matrix on the sex-split cohort,
# exactly as T.odds_ratio/T.cramers_v are used elsewhere in main())
F11 = ['neck_pain_present', 'muscle_symptoms_present', 'tmj_pain_rating', 'disability_rating',
       'headache_intensity', 'diet_score', 'jaw_function_score', 'earache_present',
       'tinnitus_present', 'vertigo_present', 'hearing_loss_present']
Vf, Nf, _ = T.association_matrix(df[df.sex == 'F'], F11)
Vm, Nm, _ = T.association_matrix(df[df.sex == 'M'], F11)
n_f, n_m = int((df.sex == 'F').sum()), int((df.sex == 'M').sum())
print(f'panel f: women n={n_f}, men n={n_m}')

# ---- panel e (REVISED for Communications Medicine): age-adjusted Firth logistic
# estimates from revision_stats/output/B2_sex_interaction_adjusted.csv
# (model: outcome ~ predictor * sex + age; profile-likelihood 95% CIs; penalised LR test p)
adj = pd.read_csv(os.path.join(S.REV, 'B2_sex_interaction_adjusted.csv'))
E_PAIRS = [('Earache', 'Vertigo', 'Vertigo x earache'),
           ('Earache', 'Tinnitus', 'Tinnitus x earache'),
           ('Vertigo', 'Tinnitus', 'Tinnitus x vertigo')]
e_rows = []
for a, b, lab in E_PAIRS:
    r = adj[(adj.outcome == a) & (adj.predictor == b)].iloc[0]
    e_rows.append(dict(label=lab, or_f=r.adj_OR_F, lo_f=r.adj_OR_F_lo, hi_f=r.adj_OR_F_hi, n_f=r.n_F,
                       or_m=r.adj_OR_M, lo_m=r.adj_OR_M_lo, hi_m=r.adj_OR_M_hi, n_m=r.n_M,
                       p=r.adj_p_interaction))
    print(f"[panel e] {lab}: F {r.adj_OR_F:.2f} ({r.adj_OR_F_lo:.2f}-{r.adj_OR_F_hi:.2f}) "
          f"M {r.adj_OR_M:.2f} ({r.adj_OR_M_lo:.2f}-{r.adj_OR_M_hi:.2f}) p {r.adj_p_interaction:.4f}")

# ---------------------------------------------------------------- figure
fig = plt.figure(figsize=(180 * MM, 218 * MM))
gs = fig.add_gridspec(4, 2, height_ratios=[1.0, 1.0, 0.72, 1.55],
                       left=0.205, right=0.975, top=0.955, bottom=0.088,
                       hspace=0.95, wspace=0.42)
ax = {
    'a': fig.add_subplot(gs[0, 0]), 'b': fig.add_subplot(gs[0, 1]),
    'c': fig.add_subplot(gs[1, 0]), 'd': fig.add_subplot(gs[1, 1]),
}
# panel e keeps a right-hand margin (20% of the row) inside its own cell so
# the "interaction p" column and the legend sit outside the data box without
# ever being clipped by the page edge.
ax['e'] = fig.add_subplot(gs[2, :])
e_pos = ax['e'].get_position()
ax['e'].set_position([e_pos.x0, e_pos.y0, e_pos.width * 0.80, e_pos.height])
gs_f = gs[3, :].subgridspec(1, 3, width_ratios=[1, 1, 0.045], wspace=0.07)
ax['f1'] = fig.add_subplot(gs_f[0, 0])
ax['f2'] = fig.add_subplot(gs_f[0, 1])
cax = fig.add_subplot(gs_f[0, 2])

HATCH_F, HATCH_M = '..', '//'
plt.rcParams['hatch.linewidth'] = 0.4


def note(axis, text, dy=0.052):
    """Caption placed below an axes' rendered extent (accounts for rotated tick labels)."""
    pos = axis.get_position()
    fig.text(pos.x0, pos.y0 - dy, text, fontsize=5.3, color=NOTE, va='top')

# a -- symptom prevalence by sex ------------------------------------------
A = ax['a']
y = np.arange(len(BIN_FEATS))[::-1]
for yi, feat in zip(y, BIN_FEATS):
    pf, nf = pct(s3.loc[feat, 'Female']); pm, nm = pct(s3.loc[feat, 'Male'])
    A.barh(yi + 0.19, pf, height=0.34, color='white', edgecolor=DARK, lw=0.6, hatch=HATCH_F)
    A.barh(yi - 0.19, pm, height=0.34, color='white', edgecolor=DARK, lw=0.6, hatch=HATCH_M)
    p = s3.loc[feat, 'p']
    A.text(1.015, yi, f'{sig_stars(p)}  {fmt_p(p)}',
           va='center', ha='left', fontsize=5.2, color=NOTE, transform=A.get_yaxis_transform())
A.set_yticks(y, [lbl(f) for f in BIN_FEATS])
A.set_xlim(0, 100); A.set_xlabel('Prevalence (%)')
A.tick_params(axis='y', length=0)
A.set_title('Symptom prevalence by sex')
handles = [plt.Rectangle((0, 0), 1, 1, facecolor='white', edgecolor=DARK, lw=0.6, hatch=HATCH_F),
           plt.Rectangle((0, 0), 1, 1, facecolor='white', edgecolor=DARK, lw=0.6, hatch=HATCH_M)]
S.letter(fig, A, 'a')

# shared female/male legend for a and c (encoding is identical in both)
fig.legend(handles, ['Female', 'Male'], loc='upper center', bbox_to_anchor=(0.5, 0.998),
           ncol=2, frameon=False, handlelength=1.6, fontsize=6, columnspacing=1.2)

# b -- symptom prevalence by age -------------------------------------------
B = ax['b']
xg = np.arange(len(BIN_FEATS_AGE))
w = 0.26
for i, (g, col) in enumerate(S.AGE_COLS.items()):
    vals = [pct(s2.loc[f, f'{g} years'])[0] for f in BIN_FEATS_AGE]
    B.bar(xg + (i - 1) * w, vals, width=w, color=col, label=g)
B.set_xticks(xg, [wlbl(f) for f in BIN_FEATS_AGE], rotation=0, ha='center')
B.set_ylim(0, 100); B.set_ylabel('Prevalence (%)')
B.legend(frameon=False, loc='upper right', handlelength=1.2, fontsize=5.5, ncol=1)
B.set_title('Symptom prevalence by age')
note(B, 'All six comparisons p < 0.0001 ($\\chi^2$ test)', dy=0.052)
S.letter(fig, B, 'b')

# c -- recorded severity by sex --------------------------------------------
C = ax['c']
y = np.arange(len(ORD_FEATS))[::-1]
pmax = 0.0
for yi, feat in zip(y, ORD_FEATS):
    mf, *_ = med(s3.loc[feat, 'Female']); mm, *_ = med(s3.loc[feat, 'Male'])
    C.barh(yi + 0.19, mf, height=0.34, color='white', edgecolor=DARK, lw=0.6, hatch=HATCH_F)
    C.barh(yi - 0.19, mm, height=0.34, color='white', edgecolor=DARK, lw=0.6, hatch=HATCH_M)
    C.text(mf + 0.12, yi + 0.19, f'{mf:.0f}', va='center', ha='left', fontsize=5.5, color=DARK)
    C.text(mm + 0.12, yi - 0.19, f'{mm:.0f}', va='center', ha='left', fontsize=5.5, color=DARK)
    pmax = max(pmax, s3.loc[feat, 'p'])
C.set_yticks(y, [lbl(f) for f in ORD_FEATS])
C.set_xlim(0, 10.6); C.set_xlabel('Median recorded score (0-10)')
C.tick_params(axis='y', length=0)
C.set_title('Recorded severity by sex')
note(C, f'All six comparisons significant, p ≤ {pmax:.4f} (Mann-Whitney U)', dy=0.038)
S.letter(fig, C, 'c')

# d -- recorded severity by age --------------------------------------------
D = ax['d']
xg = np.arange(len(ORD_FEATS))
for i, (g, col) in enumerate(S.AGE_COLS.items()):
    vals = [med(s2.loc[f, f'{g} years'])[0] for f in ORD_FEATS]
    D.bar(xg + (i - 1) * w, vals, width=w, color=col, label=g)
D.set_xticks(xg, [wlbl(f) for f in ORD_FEATS], rotation=0, ha='center', fontsize=5.0)
D.set_ylim(0, 10.6); D.set_ylabel('Median recorded score (0-10)')
D.set_title('Recorded severity by age')
note(D, 'All six comparisons p < 0.0001 (Kruskal-Wallis test)', dy=0.052)
S.letter(fig, D, 'd')

# e -- sex differences in otologic coupling --------------------------------
E = ax['e']
ye = np.arange(len(e_rows))[::-1]
for yi, r in zip(ye, e_rows):
    E.errorbar(r['or_f'], yi + 0.15, xerr=[[r['or_f'] - r['lo_f']], [r['hi_f'] - r['or_f']]],
               fmt='o', mfc='white', mec=DARK, ecolor=DARK, ms=4, mew=0.9, capsize=2, lw=0.8, zorder=3)
    E.errorbar(r['or_m'], yi - 0.15, xerr=[[r['or_m'] - r['lo_m']], [r['hi_m'] - r['or_m']]],
               fmt='^', mfc=DARK, mec=DARK, ecolor=DARK, ms=4.5, mew=0.9, capsize=2, lw=0.8, zorder=3)
    E.text(1.06, yi, fmt_p(r['p']), va='center', ha='left', fontsize=5.5,
           color='#B22222', transform=E.get_yaxis_transform(), linespacing=1.25, clip_on=False)
E.set_xscale('log')
E.axvline(1, color='#888888', lw=0.7, ls='--')
E.set_yticks(ye, [r['label'] for r in e_rows])
E.tick_params(axis='y', length=0)
E.set_ylim(ye.min() - 0.55, ye.max() + 0.55)
E.text(1.06, ye.max() + 0.55, 'Interaction', va='bottom', ha='left', fontsize=5.5,
       fontweight='bold', color='#B22222', transform=E.get_yaxis_transform(), clip_on=False)
E.set_xlim(1, 60)
assert max(r['hi_m'] for r in e_rows) < 60, 'CI exceeds axis'
E.xaxis.set_major_locator(matplotlib.ticker.FixedLocator([1, 2, 5, 10, 20, 50]))
E.xaxis.set_major_formatter(matplotlib.ticker.FixedFormatter(['1', '2', '5', '10', '20', '50']))
E.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
E.set_xlabel('Age-adjusted odds ratio (log scale, 95% profile-likelihood CI)')
E.set_title('Sex differences in otologic coupling')
h_e = [plt.Line2D([0], [0], marker='o', mfc='white', mec=DARK, color='none', lw=0, ms=4, mew=0.9),
       plt.Line2D([0], [0], marker='^', mfc=DARK, mec=DARK, color='none', lw=0, ms=4.5, mew=0.9)]
E.legend(h_e, ['Women', 'Men'], frameon=False, loc='upper right', handlelength=1.2, fontsize=5.5, ncol=1)
S.letter(fig, E, 'e')

# f -- sex-stratified association matrices ---------------------------------
labels = [S.pretty(f) for f in F11]
cmap = matplotlib.colormaps['viridis'].copy()
cmap.set_bad('#DCDCDC')
Af = np.ma.masked_invalid(Vf.loc[F11, F11].values)
Am = np.ma.masked_invalid(Vm.loc[F11, F11].values)
np.fill_diagonal(Af, np.nan); np.fill_diagonal(Am, np.nan)
# legend: restricted to associations estimable in BOTH strata with >= 50 pairwise complete cases
ok = (Nf.loc[F11, F11].values >= 50) & (Nm.loc[F11, F11].values >= 50) & np.isfinite(Af.filled(np.nan)) & np.isfinite(Am.filled(np.nan))
print(f'[panel f] cells kept (off-diagonal): {int(ok.sum()) - 0} of {len(F11)*(len(F11)-1)}')
Af = np.where(ok, Af.filled(np.nan), np.nan); Am = np.where(ok, Am.filled(np.nan), np.nan)
Af, Am = np.ma.masked_invalid(Af), np.ma.masked_invalid(Am)
assert np.nanmax([Af.filled(np.nan), Am.filled(np.nan)]) <= 0.85
vmax = 0.85   # common scale across Figs 2, 4 and 6 (legend)
im = None
for axk, M, title, n in [('f1', Af, f'Women (n = {n_f:,})', n_f), ('f2', Am, f'Men (n = {n_m:,})', n_m)]:
    axm = ax[axk]
    im = axm.imshow(M, cmap=cmap, vmin=0, vmax=vmax)
    axm.set_xticks(range(len(F11)), labels, rotation=50, ha='right', rotation_mode='anchor', fontsize=5.3)
    axm.set_yticks(range(len(F11)), labels if axk == 'f1' else [], fontsize=5.3)
    axm.set_title(title, fontsize=6.5)
    axm.tick_params(length=0)
    for s in axm.spines.values():
        s.set_visible(False)
cb = fig.colorbar(im, cax=cax)
cb.ax.set_title("Cramér's V", fontsize=5.5, pad=3, loc="left")
cp = cax.get_position(); cax.set_position([cp.x0 - 4 * S.MM / (180 * S.MM), cp.y0, cp.width, cp.height])
cb.ax.tick_params(labelsize=5.3, length=2)
S.letter(fig, ax['f1'], 'f')

fig.text(0.205, 0.006,
          'Grey squares on the diagonal are undefined (a feature compared with itself).',
          fontsize=5.3, color=NOTE, va='bottom')

for k in ('b', 'd'):
    ax[k].yaxis.grid(True, color='#EBEBEB', lw=0.5); ax[k].set_axisbelow(True)
for k in ('a', 'c'):
    ax[k].xaxis.grid(True, color='#EBEBEB', lw=0.5); ax[k].set_axisbelow(True)
ax['e'].xaxis.grid(True, which='both', color='#EBEBEB', lw=0.4); ax['e'].set_axisbelow(True)

S.save(fig, 'Figure5')
