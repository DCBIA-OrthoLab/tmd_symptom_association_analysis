#!/usr/bin/env python3
"""
Figure 6 at Nature Communications print size (age-stratified associations).

Every value is read from tmd_audit/results/age_stratified_pairs.csv or
recomputed with the functions in tmd_audit/tmd_analysis.py; the script
stops (assertion) if a recomputed value disagrees with the logged one in
key_results.txt.

    python make_figure6.py
"""
import itertools, json, os, sys
import numpy as np
import pandas as pd
from scipy.stats import pearsonr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker
from matplotlib.patches import Ellipse
from matplotlib.collections import LineCollection

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import figstyle as S
AUDIT, RES = S.AUDIT, S.RES
sys.path.insert(0, AUDIT)
import tmd_analysis as T

ORANGE, BLUE, DARK, GREY = S.ORANGE, S.BLUE, S.DARK, S.GREY
AGE_COLS, DOMAIN_COLS, NOTE = S.AGE_COLS, S.DOMAIN_COLS, S.NOTE
AGE_LABELS = ['12-19', '20-39', '40-59']

# ---------------------------------------------------------------- data
age = pd.read_csv(os.path.join(RES, 'age_stratified_pairs.csv'))
feats = sorted(set(age.feature_1) | set(age.feature_2))
assert len(feats) == 27

est = age[age['estimable_all_groups']].copy()
assert len(est) == 213

# domain assignment, identical to tmd_analysis.main()'s WITHIN-DOMAIN VS CROSS-DOMAIN block
DOMAIN_MAP = {
    'neck_pain_present': 'musculoskeletal', 'muscle_symptoms_present': 'musculoskeletal',
    'muscle_pain_score': 'musculoskeletal', 'muscle_pain_location': 'musculoskeletal',
    'tmj_pain_rating': 'pain', 'headache_intensity': 'pain',
    'average_daily_pain_intensity': 'pain', 'headache_frequency': 'pain',
    'headache_location': 'pain', 'pain_aggravating_factors': 'pain', 'joint_pain_areas': 'pain',
    'disability_rating': 'functional', 'diet_score': 'functional',
    'jaw_function_score': 'functional', 'jaw_clicking': 'functional',
    'jaw_crepitus': 'functional', 'maximum_opening': 'functional',
    'maximum_opening_without_pain': 'functional', 'joint_arthritis_location': 'functional',
    'disc_displacement': 'functional', 'jaw_locking': 'functional',
    'earache_present': 'otologic', 'tinnitus_present': 'otologic',
    'vertigo_present': 'otologic', 'hearing_loss_present': 'otologic',
    'sleep_disorder_type': 'sleep_airway', 'sleep_apnea_diagnosed': 'sleep_airway',
    'airway_obstruction_present': 'sleep_airway',
    'depression_present': 'systemic', 'fibromyalgia_present': 'systemic',
    'autoimmune_condition': 'systemic', 'migraine_history': 'systemic',
    'back_pain_present': 'systemic',
    'appliance_history': 'treatment', 'current_appliance': 'treatment',
    'physical_therapy_status': 'treatment', 'current_medications': 'treatment',
    'previous_medications': 'treatment', 'pain_relieving_factors': 'treatment',
    'adverse_reactions': 'treatment',
}
DOM_ORDER = ['musculoskeletal', 'pain', 'functional', 'otologic', 'sleep_airway', 'systemic', 'treatment']
DOM_LABEL = {'musculoskeletal': 'Musculoskeletal', 'pain': 'Pain', 'functional': 'Functional',
             'otologic': 'Otologic', 'sleep_airway': 'Sleep / airway', 'systemic': 'Systemic',
             'treatment': 'Treatment', 'cross': 'Cross-domain'}


def pair_domain(f1, f2):
    d1, d2 = DOMAIN_MAP.get(f1), DOMAIN_MAP.get(f2)
    return d1 if d1 == d2 and d1 is not None else 'cross'


est['domain'] = [pair_domain(a, b) for a, b in zip(est.feature_1, est.feature_2)]
chk = est.domain.value_counts()
assert chk.get('musculoskeletal', 0) == 1 and chk.get('pain', 0) == 9 and chk.get('functional', 0) == 10 \
    and chk.get('otologic', 0) == 6 and chk.get('sleep_airway', 0) == 3 and chk.get('treatment', 0) == 1 \
    and chk.get('cross', 0) == 183, 'domain pair counts changed'

# feature display order: grouped by domain (readability), alphabetical within domain,
# unmapped features ('onset_triggers') appended last -- a layout choice, not a data choice
dom_rank = {f: DOM_ORDER.index(DOMAIN_MAP[f]) if f in DOMAIN_MAP else len(DOM_ORDER) for f in feats}
feat_order = sorted(feats, key=lambda f: (dom_rank[f], f))
# legend: 'All 27 features are shown in the same order as in Fig. 2' -- decreasing mean
# connectivity (mean V over the full-cohort matrix), identical to make_figure2.py
_m = pd.read_csv(os.path.join(S.RES, 'cramers_v_matrix.csv'), index_col=0).astype(float)
np.fill_diagonal(_m.values, np.nan)
feat_order = list(_m.mean(axis=1).sort_values(ascending=False).index)
assert sorted(feat_order) == sorted(feats)

# panel a -- full 27x27 matrices, only the 213 shared-estimable cells filled
mats = {}
for g in AGE_LABELS:
    M = pd.DataFrame(np.nan, index=feat_order, columns=feat_order, dtype=float)
    for _, r in est.iterrows():
        M.loc[r.feature_1, r.feature_2] = r[f'V_{g}']
        M.loc[r.feature_2, r.feature_1] = r[f'V_{g}']
    mats[g] = M

# panel b -- youngest vs oldest, Pearson r recomputed from the 213 estimable pairs
r_yo, p_yo = pearsonr(est['V_12-19'], est['V_40-59'])
# sanity vs key_results.txt logged value (rounds to 0.616)
assert abs(round(r_yo, 3) - 0.616) < 1e-9

# panel c -- agreement across all three group pairings
r12, _ = pearsonr(est['V_12-19'], est['V_20-39'])
r23, _ = pearsonr(est['V_20-39'], est['V_40-59'])
r13, _ = pearsonr(est['V_12-19'], est['V_40-59'])
assert abs(round(r12, 3) - 0.616) < 1e-9
assert abs(round(r23, 3) - 0.641) < 1e-9
assert abs(round(r13, 3) - 0.616) < 1e-9
# r12 and r13 both round to 0.616 but are NOT identical (0.6162 vs 0.6158) -- a genuine
# near-coincidence in the data, not the copy error the old figure's single "0.616 / 0.616"
# label could be read as. Reported in the discrepancy log below.
print(f'panel c: r12={r12:.4f} r23={r23:.4f} r13={r13:.4f}  '
      f'(12-19 vs 20-39 and 12-19 vs 40-59 agree to 3 dp but differ at the 4th)')

# panel d -- change in V by domain
est['change'] = est['V_40-59'] - est['V_12-19']
dom_counts = est.domain.value_counts()

# panel e -- the 12 associations with the largest |change|, both endpoints plotted
top_e = est.reindex(est['change'].abs().sort_values(ascending=False).index).head(12)
top_e = top_e.iloc[::-1].reset_index(drop=True)  # smallest at bottom -> largest at top on barh-style plot
n_zero_1219 = int((est['V_12-19'] == 0).sum())
n_zero_4059 = int((est['V_40-59'] == 0).sum())
print(f'exact V=0 cells (bias-correction floor): 12-19: {n_zero_1219}/213, '
      f'20-39: {int((est["V_20-39"] == 0).sum())}/213, 40-59: {n_zero_4059}/213')

# ---------------------------------------------------------------- figure
FIGW, FIGH = 180.0, 225.0
fig = plt.figure(figsize=(FIGW * S.MM, FIGH * S.MM))


def xf(mm):
    return mm / FIGW


def yf(mm):
    return mm / FIGH


def rect(x0, y0, w, h):
    """mm rectangle (x0,y0 = bottom-left) -> figure-fraction [left, bottom, width, height]."""
    return [xf(x0), yf(y0), xf(w), yf(h)]


# ------------------------------------------------------------ panel a geometry (top of page)
# No x tick labels (triangle + identical row/column order means the diagonal maps each
# column to its row); that frees the ~26 mm band that used to hold rotated column labels,
# which goes into making the matrices themselves as large as the width allows.
A_TITLE_Y = FIGH - 7          # title/letter baseline
A_NOTE_Y = FIGH - 11           # note sits on its own line below the title
A_MAT_TOP = FIGH - 15          # top of the 3 matrices

row_lab_w, cb_w, gap = 30, 5, 1.5
right_margin = 8              # room for colourbar tick numerals
a_left_margin = 1
mat_w = (FIGW - a_left_margin - row_lab_w - 4 * gap - cb_w - right_margin) / 3
A_MAT_H = mat_w               # square cells: axes height = axes width
A_MAT_BOTTOM = A_MAT_TOP - A_MAT_H

row_spacing_mm = A_MAT_H / 27
assert row_spacing_mm >= 1.6, f'row spacing {row_spacing_mm:.2f} mm < 1.6 mm minimum'

axm = []
x0 = a_left_margin + row_lab_w + gap
for i in range(3):
    axm.append(fig.add_axes(rect(x0, A_MAT_BOTTOM, mat_w, A_MAT_H)))
    x0 += mat_w + gap
ax_cb = fig.add_axes(rect(x0 + 1, A_MAT_BOTTOM, cb_w, A_MAT_H))

# domain-block boundaries in the shared row/column order, for the separator lines
dom_seq = [DOMAIN_MAP.get(f, 'zz') for f in feat_order]
block_bounds = [i - 0.5 for i in range(1, len(dom_seq)) if dom_seq[i] != dom_seq[i - 1]]

n_above = sum(int((mats[g].values > 0.85).sum()) // 2 for g in AGE_LABELS)
print(f'[panel a] pair-cells above 0.85 (shown at the top colour, colourbar extended): {n_above}')
vmax = 0.85   # common scale across Figs 2, 4 and 6 (legend)
im = None
n = len(feat_order)
labels_pretty = [S.pretty(f) for f in feat_order]
for i, (g, ax) in enumerate(zip(AGE_LABELS, axm)):
    M = mats[g].values.copy()
    diag = np.eye(n, dtype=bool)
    disp = np.ma.masked_invalid(M)
    im = ax.imshow(disp, cmap='viridis', vmin=0, vmax=vmax, aspect='equal')
    ax.imshow(np.ma.masked_where(~diag, np.ones((n, n))), cmap=matplotlib.colors.ListedColormap([GREY]),
              vmin=0, vmax=1, aspect='equal')
    ax.set_facecolor('white')
    ax.set_xticks([]); ax.set_yticks(range(n))
    ax.tick_params(axis='y', length=0, pad=1.5)
    if i == 0:
        ax.set_yticklabels(labels_pretty, fontsize=5.0)
    else:
        ax.set_yticklabels([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title(g, fontsize=7, fontweight='bold', color=AGE_COLS[g], pad=3)

cb = fig.colorbar(im, cax=ax_cb, extend='max')
cb.ax.set_title("Cramér's V", fontsize=6, pad=3, loc="left")
cb.ax.tick_params(labelsize=5.5, length=2)

fig.text(xf(a_left_margin), yf(A_TITLE_Y), 'a', fontsize=8, fontweight='bold', va='bottom', ha='left')
fig.text(xf(a_left_margin + 8), yf(A_TITLE_Y), 'Age-stratified association matrices',
          fontsize=7, fontweight='bold', va='bottom', ha='left')
fig.text(xf(FIGW - right_margin), yf(A_NOTE_Y),
          'Same feature order as Fig. 2a; columns follow the '
          'row order. 213 pairs with n ≥ 40 in every age group; identical cells shown in each matrix.',
          fontsize=5.5, color=NOTE, va='bottom', ha='right')

# ------------------------------------------------------------ panels b-e geometry
BC_TITLE_Y = A_MAT_BOTTOM - 5
BC_TOP = BC_TITLE_Y - 4
BC_H = 52
BC_BOTTOM = BC_TOP - BC_H

DE_TITLE_Y = BC_BOTTOM - 10
DE_TOP = DE_TITLE_Y - 4
DE_BOTTOM_MARGIN = 10
DE_H = 46                     # d/e height; the strip below holds panel f
DE_BOTTOM = DE_TOP - DE_H
assert DE_BOTTOM > 6, f'panel d/e runs off the bottom of the page ({DE_BOTTOM:.1f} mm)'

col_gap = 12
col_left_w = (FIGW - 2 * 16 - col_gap) / 2   # 16mm side margins for axis-label room
B_LEFT = 16
C_LEFT = B_LEFT + col_left_w + col_gap

axb = fig.add_axes(rect(B_LEFT, BC_BOTTOM, col_left_w, BC_H))
dom_col = est.domain.map(lambda d: DOMAIN_COLS.get(d, '#AAAAAA'))
for d in DOM_ORDER + ['cross']:
    sub = est[est.domain == d]
    if sub.empty:
        continue
    axb.scatter(sub['V_12-19'], sub['V_40-59'], s=12 if d != 'cross' else 6,
                marker={'musculoskeletal': 'o', 'pain': 's', 'functional': '^', 'otologic': 'D',
                        'sleep_airway': 'X', 'systemic': 'v', 'treatment': 'P'}.get(d, 'o'),
                c=DOMAIN_COLS.get(d, '#AAAAAA'), alpha=1.0 if d != 'cross' else 0.5,
                lw=0, zorder=3 if d != 'cross' else 2, label=DOM_LABEL[d])
axb.plot([0, 1], [0, 1], color=GREY, lw=0.8, ls='--', zorder=1)
axb.text(0.72, 0.80, 'Identity line', color=GREY, fontsize=5.5, rotation=34,
          transform=axb.transAxes)
axb.set_xlim(-0.02, 0.9); axb.set_ylim(-0.02, 0.9)
axb.set_xlabel("Cramér's V in patients aged 12-19")
axb.set_ylabel("Cramér's V in patients aged 40-59")
axb.set_title('Youngest-versus-oldest agreement')
axb.text(0.03, 0.97, f'Pearson r = {r_yo:.3f}\nPairs = {len(est)}', transform=axb.transAxes,
          fontsize=6, va='top', ha='left')
axb.legend(frameon=False, loc='lower right', handlelength=1.0, labelspacing=0.3,
           borderaxespad=0.2, fontsize=5.2, markerscale=1.2)
S.letter(fig, axb, 'b')

# ---- panel c: triangle of between-group agreement
axc = fig.add_axes(rect(C_LEFT, BC_BOTTOM, col_left_w, BC_H))
axc.set_xlim(0, 1); axc.set_ylim(0, 1); axc.axis('off')
pos = {'12-19': (0.18, 0.18), '20-39': (0.5, 0.86), '40-59': (0.82, 0.18)}
edges = [('12-19', '20-39', r12), ('20-39', '40-59', r23), ('12-19', '40-59', r13)]
for g1, g2, r in edges:
    x1, y1 = pos[g1]; x2, y2 = pos[g2]
    axc.plot([x1, x2], [y1, y2], color=GREY, lw=1.4, zorder=1)
    mx, my = (x1 + x2) / 2, (y1 + y2) / 2
    dx, dy = x2 - x1, y2 - y1
    off = (-dy, dx); norm = np.hypot(*off)
    ox, oy = 0.06 * off[0] / norm, 0.06 * off[1] / norm
    axc.text(mx + ox, my + oy, f'r = {r:.3f}', fontsize=6, fontweight='bold', ha='center', va='center')
for g, (x, y) in pos.items():
    axc.add_patch(Ellipse((x, y), 0.30, 0.16, color=AGE_COLS[g], zorder=2))
    axc.text(x, y, g, ha='center', va='center', fontsize=6.5, fontweight='bold', color='white', zorder=3)
axc.text(0.5, -0.02, '213 identical variable pairs in each comparison', transform=axc.transAxes,
          fontsize=5.5, color=NOTE, ha='center', va='top')
axc.set_title('Agreement across all age groups')
S.letter(fig, axc, 'c')

# ---- panel d: age-related change in V by domain
D_LEFT, D_W = 24, 47           # panel d: compact; extra left room for the rotated domain labels
E_LABEL_W = 50                 # room reserved left of panel e's axis for long pair names
E_LEFT = D_LEFT + D_W + 8 + E_LABEL_W
E_W = FIGW - right_margin - E_LEFT
axd = fig.add_axes(rect(D_LEFT, DE_BOTTOM, D_W, DE_H))
dom_plot_order = [d for d in DOM_ORDER if dom_counts.get(d, 0) > 0] + ['cross']
box_data = [est[est.domain == d]['change'].values for d in dom_plot_order]
bp = axd.boxplot(box_data, positions=range(len(dom_plot_order)), widths=0.55, showfliers=False,
                  patch_artist=True, medianprops=dict(color='black', lw=1.0),
                  whiskerprops=dict(lw=0.7), capprops=dict(lw=0.7), boxprops=dict(lw=0.7))
for patch, d in zip(bp['boxes'], dom_plot_order):
    patch.set_facecolor(DOMAIN_COLS.get(d, '#AAAAAA')); patch.set_alpha(0.35)
    patch.set_edgecolor(DOMAIN_COLS.get(d, '#AAAAAA'))
rng = np.random.default_rng(0)
axd.set_ylim(-0.46, 0.52)
for i, d in enumerate(dom_plot_order):
    y = est[est.domain == d]['change'].values
    x = i + rng.uniform(-0.13, 0.13, size=len(y))
    axd.scatter(x, y, s=5, color=DOMAIN_COLS.get(d, '#AAAAAA'), zorder=3, lw=0)
axd.axhline(0, color='#C0392B', lw=0.7, ls='--', zorder=1)
axd.set_xticks(range(len(dom_plot_order)))
axd.set_xticklabels([DOM_LABEL[d] for d in dom_plot_order], fontsize=5.2, rotation=30, ha='right',
                     rotation_mode='anchor')
for i, d in enumerate(dom_plot_order):
    axd.text(i, 0.485, f'n={dom_counts.get(d, 0)}', fontsize=5.0, ha='center', va='top', color=NOTE)
axd.set_ylabel('Change in Cramér\'s V\n(40-59 minus 12-19)')
axd.set_title('Age-related change by domain')
S.letter(fig, axd, 'd')

# ---- panel e: associations changing the most
axe = fig.add_axes(rect(E_LEFT, DE_BOTTOM, E_W, DE_H))
y = np.arange(len(top_e))
labels_e = [f'{S.pretty(f1)} — {S.pretty(f2)}'
            for f1, f2 in zip(top_e.feature_1, top_e.feature_2)]
for yi, v0, v1 in zip(y, top_e['V_12-19'], top_e['V_40-59']):
    axe.plot([v0, v1], [yi, yi], color=GREY, lw=1.0, zorder=1)
axe.scatter(top_e['V_12-19'], y, s=14, color=AGE_COLS['12-19'], zorder=3, lw=0, label='12-19')
axe.scatter(top_e['V_40-59'], y, s=14, color=AGE_COLS['40-59'], zorder=3, lw=0, label='40-59')
axe.set_yticks(y, labels_e, fontsize=5.3)
axe.tick_params(axis='y', length=0)
axe.set_xlim(0, 0.5)
axe.set_xlabel("Cramér's V")
axe.set_title('Associations changing the most')
axe.legend(frameon=False, loc='lower right', handlelength=1.0, fontsize=5.5, borderaxespad=0.2)
S.letter(fig, axe, 'e')

# ---- panel f: between-age-group correlations vs the split-half repeatability ceiling
import re as _re
_kr = open(os.path.join(S.RES, 'key_results.txt')).read()
SPLIT_HALF = float(_re.search(r'mean ceiling:\s*([0-9.]+)', _kr).group(1))
assert np.isclose(SPLIT_HALF, 0.474)
# REVISED: each half holds half the patients, so the raw split-half r understates the
# repeatability of a full-size group; Spearman-Brown step-up r_full = 2r / (1 + r)
SPLIT_HALF_RAW = SPLIT_HALF
SPLIT_HALF = 2 * SPLIT_HALF_RAW / (1 + SPLIT_HALF_RAW)
assert np.isclose(SPLIT_HALF, 0.643, atol=5e-4)
from scipy.stats import pearsonr as _pr
f_pairs = [('12-19', '20-39'), ('20-39', '40-59'), ('12-19', '40-59')]
f_r = [_pr(est[f'V_{g1}'], est[f'V_{g2}'])[0] for g1, g2 in f_pairs]
print('[panel f] r =', [round(r, 3) for r in f_r], ' split-half reference =', SPLIT_HALF)
F_TOP = DE_BOTTOM - 21
F_H = 13
axf = fig.add_axes(rect(40, F_TOP - F_H, 95, F_H))
yf_ = np.arange(3)[::-1]
axf.barh(yf_, f_r, height=0.6, color=S.DARK)
for yi, r in zip(yf_, f_r):
    axf.text(r - 0.01, yi, f'r = {r:.3f}', va='center', ha='right', fontsize=5.5, color='white')
axf.axvline(SPLIT_HALF_RAW, color='#BBBBBB', lw=0.6, ls=':')
axf.axvline(SPLIT_HALF, color='#C0392B', lw=0.8, ls='--')
axf.text(SPLIT_HALF_RAW - 0.005, 1.04, f'Half-sample, r = {SPLIT_HALF_RAW:.3f}',
         transform=axf.get_xaxis_transform(), fontsize=5.0, color='#888888', va='bottom', ha='right')
axf.text(SPLIT_HALF + 0.005, 1.04, f'Repeatability (Spearman-Brown), r = {SPLIT_HALF:.3f}',
         transform=axf.get_xaxis_transform(), fontsize=5.5, color='#C0392B', va='bottom')
axf.set_yticks(yf_, [f'{g1} vs {g2} years' for g1, g2 in f_pairs])
axf.tick_params(axis='y', length=0)
axf.set_xlim(0, 0.8)
axf.set_xlabel("Pearson's r across the 213 feature pairs")
axf.set_title('Between-group agreement vs repeatability', pad=10)
axf.xaxis.grid(True, color='#EBEBEB', lw=0.5); axf.set_axisbelow(True)
S.letter(fig, axf, 'f', x=0.008)

for ax in (axb, axd, axe):
    ax.yaxis.grid(True, color='#EBEBEB', lw=0.5); ax.set_axisbelow(True)
axe.xaxis.grid(True, color='#EBEBEB', lw=0.5)

S.save(fig, 'Figure6')
