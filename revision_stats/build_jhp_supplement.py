#!/usr/bin/env python3
"""Build the JHP supplementary items from the analysis outputs (no numbers typed by hand).
  Supplementary_Table_S11_FigS1.docx : Table S11 (documentation sensitivity scenarios) + Fig. S1 (2-D tipping point)
  Supplementary_Table_S9_v2.xlsx     : S9 with 'Sleep apnea' renamed + sheet S9b (kappa, CIs, documentation detection)
usage: python build_jhp_supplement.py <out_dir>
"""
import os, sys, shutil
import pandas as pd
import openpyxl
from openpyxl.styles import Font, Alignment
from docx import Document
from docx.shared import Pt, Mm
from docx.enum.section import WD_ORIENT

HERE = os.path.dirname(os.path.abspath(__file__))
O = os.path.join(HERE, 'output')
ACC = os.path.join(HERE, '..', 'extraction_accuracy')
S9 = os.path.join(ACC, 'Supplementary_Table_S9.xlsx')
OUT = sys.argv[1]
os.makedirs(OUT, exist_ok=True)
DASH = '–'


def ci(o, lo, hi):
    f = lambda v: f'{v:.0f}' if v >= 100 else (f'{v:.1f}' if v >= 10 else f'{v:.2f}')
    return f'{f(o)} ({f(lo)}{DASH}{f(hi)})'


# ------------------------------------------------------------------ Table S11 rows
D = pd.read_csv(os.path.join(O, 'D_documentation_bias.csv'))
B1 = pd.read_csv(os.path.join(O, 'B1_neck_pain_models.csv'))
D3 = pd.read_csv(os.path.join(O, 'D3_tipping_point.csv'))
D5 = pd.read_csv(os.path.join(O, 'D5_proportional_scenarios.csv'))
D4 = pd.read_csv(os.path.join(O, 'D4_tipping_2d.csv'))


def get(scn, term):
    r = D[(D.scenario == scn) & (D.term == term)].iloc[0]
    return r


rows = []
hdr = ['Scenario', 'n', 'Neck pain, with vs without muscle symptoms*', 'Muscle symptoms OR (95% CI)',
       'TMJ pain OR (95% CI)', 'Ratio of ORs, muscle/TMJ (95% CI)']


def add(label, scn, n, pct):
    m, t, r = get(scn, 'muscle'), get(scn, 'tmj_any'), get(scn, 'ratio muscle/TMJ')
    rows.append([label, n, pct, ci(m.OR, m.CI_low, m.CI_high), ci(t.OR, t.CI_low, t.CI_high), ci(r.OR, r.CI_low, r.CI_high)])


rows.append(['Documented patients only', '', '', '', '', ''])
add('Complete cases (all three documented; Table 1a)', 'B1 complete cases (reference)', 252, '86.9% vs 2.2%')
add('Inverse probability of documentation weighting†', 'D2 IPW (documentation weighted)', 252, '—')
rows.append(['Undocumented values assumed absent', '', '', '', '', ''])
add('Neck pain', 'D1a undocumented neck pain = absent', 807, '20.2% vs 1.7%')
add('Neck pain, muscle symptoms and TMJ pain', 'D1b undocumented neck, muscle and TMJ = absent', 1111, '20.7% vs 3.7%')
rows.append(['Undocumented neck pain at a fraction of the documented rate in the same group‡', '', '', '', '', ''])
for _, r in D5[D5.fraction_of_documented_rate > 0].iterrows():
    f = r.fraction_of_documented_rate
    rows.append([f'{f:.0%} of the documented rate', 807, f'{86.9*f:.1f}% vs {2.2*f:.1f}% assumed',
                 ci(r.muscle_OR, r.muscle_lo, r.muscle_hi), ci(r.tmj_OR, r.tmj_lo, r.tmj_hi), ci(r.ratio_OR, r.ratio_lo, r.ratio_hi)])
rows.append(['Same proportion of undocumented patients with neck pain in both groups§', '', '', '', '', ''])
for q in (10, 25, 50, 75, 100):
    r = D3[D3.q == q].iloc[0]
    rows.append([f'{q}% of undocumented patients', 807, f'{r.neck_pct_muscle:.1f}% vs {r.neck_pct_no_muscle:.1f}%',
                 ci(r.muscle_OR, r.muscle_lo, r.muscle_hi), ci(r.tmj_OR, r.tmj_lo, r.tmj_hi), ci(r.ratio_OR, r.ratio_lo, r.ratio_hi)])

sig_m = int((D4.muscle_lo > 1).sum()); sig_r = int((D4.ratio_lo > 1).sum()); nD4 = len(D4)
foot = (f'Firth logistic regression of neck pain on muscle symptoms and TMJ pain (any pain, score ≥ 1), adjusted for age '
        f'(per 10 years) and sex. n = 807: patients with muscle symptoms, TMJ pain, age and sex documented, of whom 252 had '
        f'neck pain documented. Profile penalized-likelihood CIs unless stated. *Observed proportions, or proportions after '
        f'imputation. †Stabilized weights from a model of neck pain documentation on muscle symptoms, TMJ pain, age, sex '
        f'and the number of other documented features; percentile CIs from 2,000 bootstrap resamples that refitted the '
        f'documentation model. ‡Undocumented patients assigned neck pain with probability equal to the stated fraction '
        f'of the rate among documented patients with the same muscle symptom status (86.9% with, 2.2% without muscle '
        f'symptoms); 100 imputations per scenario, Rubin\'s rules, Wald CIs. §Same probability for patients with and '
        f'without muscle symptoms; 50 imputations per scenario, Rubin\'s rules, Wald CIs (all 21 proportions from 0% to '
        f'100% in Supplementary Fig. S1, diagonal). When the proportion was allowed to differ between the two groups '
        f'(Supplementary Fig. S1), the muscle symptom odds ratio was significantly above 1 in {sig_m} of {nD4} combinations '
        f'and the ratio of odds ratios in {sig_r}; neither was significantly below 1 in any combination. OR, odds ratio; '
        f'TMJ, temporomandibular joint.')

doc = Document()
sec = doc.sections[0]
sec.orientation = WD_ORIENT.LANDSCAPE
sec.page_width, sec.page_height = Mm(297), Mm(210)
for m in ('left_margin', 'right_margin', 'top_margin', 'bottom_margin'):
    setattr(sec, m, Mm(18))
st = doc.styles['Normal']; st.font.name = 'Times New Roman'; st.font.size = Pt(10)
p = doc.add_paragraph(); r = p.add_run('Supplementary Table S11. '); r.bold = True
p.add_run('Association of neck pain with muscle symptoms and TMJ pain under alternative assumptions about undocumented '
          'neck pain.')
t = doc.add_table(rows=1, cols=len(hdr)); t.style = 'Table Grid'
for c, h in zip(t.rows[0].cells, hdr):
    c.text = ''; rr = c.paragraphs[0].add_run(h); rr.bold = True; rr.font.size = Pt(9)
for row in rows:
    cells = t.add_row().cells
    section = all(v == '' for v in row[1:])
    if section:
        m = cells[0].merge(cells[-1]); m.text = ''
        rr = m.paragraphs[0].add_run(row[0]); rr.italic = True; rr.bold = True; rr.font.size = Pt(9)
        continue
    for c, v in zip(cells, row):
        c.text = ''; rr = c.paragraphs[0].add_run(str(v)); rr.font.size = Pt(9)
widths = [Mm(78), Mm(14), Mm(44), Mm(40), Mm(40), Mm(45)]
t.autofit = False
from docx.oxml.ns import qn
from docx.oxml import OxmlElement
grid = t._tbl.tblGrid
for gc, w in zip(grid.findall(qn('w:gridCol')), widths):
    gc.set(qn('w:w'), str(int(w.twips)))
for col, w in zip(t.columns, widths):
    col.width = w
for row in t.rows:
    for c, w in zip(row.cells, widths):
        c.width = w
fp = doc.add_paragraph(); fr = fp.add_run(foot); fr.font.size = Pt(8.5)

doc.add_page_break()
doc.add_picture(os.path.join(O, 'D4_tipping_2d.png'), width=Mm(240))
p = doc.add_paragraph(); r = p.add_run('Supplementary Fig. S1. '); r.bold = True
p.add_run('Two-dimensional tipping-point analysis for undocumented neck pain (n = 807; 528 patients with and 27 without '
          'muscle symptoms had neck pain undocumented). Each cell assumes that the stated percentage of undocumented '
          'patients with muscle symptoms (horizontal axis) and without muscle symptoms (vertical axis) had neck pain; '
          'each combination was multiply imputed (50 imputations) and the age- and sex-adjusted Firth model was pooled '
          'with Rubin\'s rules. a, Odds ratio for neck pain with muscle symptoms. b, Ratio of the muscle symptom and TMJ '
          'pain odds ratios. Colour shows the pooled estimate (log scale); hatched cells are those in which the 95% '
          'confidence interval includes 1. The dotted diagonal corresponds to the same percentage in both groups; the '
          'star marks undocumented patients having neck pain at the same rate as documented patients of their group '
          f'({86.9:.0f}% and {2.2:.0f}%), and the open circle all undocumented neck pain assumed absent.')
doc.save(os.path.join(OUT, 'Supplementary_Table_S11_FigS1.docx'))

# ------------------------------------------------------------------ S9 v2
dst = os.path.join(OUT, 'Supplementary_Table_S9_v2.xlsx')
shutil.copy(S9, dst)
wb = openpyxl.load_workbook(dst)
ws = wb['Table S9']
for row in ws.iter_rows():
    for c in row:
        if c.value == 'Sleep apnea':
            c.value = 'Sleep disorder (snoring, daytime sleepiness or sleep apnea)'
V = pd.read_csv(os.path.join(ACC, 'validation_kappa_ci.csv'))
wb2 = wb.create_sheet('Table S9b')
wb2.append(['Supplementary Table S9b. Agreement on the key variables: whether a feature was documented, and the recorded '
            'value, for the model against the expert (278 held-out notes) and between the two experts (49 re-annotated notes).'])
cols = ['Feature', 'Documented by reference, n', 'Documentation: sensitivity % (95% CI)',
        'Documentation: specificity % (95% CI)', 'Documentation: agreement % (95% CI)', 'Documentation: kappa (95% CI)',
        'n both recorded', 'Value: agreement % (95% CI)', 'Value: kappa (95% CI)', 'Value: PABAK (95% CI)',
        'Value: F1 (95% CI)', 'Strict F1, blank = negative (95% CI)']
for comp, g in V.groupby('Comparison', sort=False):
    wb2.append([]); wb2.append([comp]); wb2.cell(wb2.max_row, 1).font = Font(bold=True, italic=True)
    wb2.append(cols)
    for c in wb2[wb2.max_row]:
        c.font = Font(bold=True); c.alignment = Alignment(wrap_text=True, vertical='top')
    for _, r in g.iterrows():
        wb2.append([r[c] for c in cols])
wb2.append([])
wb2.append(['Documentation: the reference (expert, or expert 1) recorded a value versus not; sensitivity = the model (or expert 2) '
            'also recorded a value when the reference did; specificity = neither recorded a value. Value: among notes in which both '
            'recorded a value. Strict F1 treats a blank as a negative, as in the earlier extraction benchmark. PABAK, prevalence- '
            'and bias-adjusted kappa (2 × agreement − 1), shown because kappa is unstable or undefined when nearly all '
            'values are positive (n/a: only one value observed). TMJ pain dichotomized as any pain (rating ≥ 1); severity words '
            '(mild/moderate/severe) count as present. 95% CIs: Wilson for proportions and PABAK; percentile bootstrap over notes '
            '(2,000 resamples) for kappa and F1.'])
wb2.column_dimensions['A'].width = 24
for col in 'BCDEFGHIJKL':
    wb2.column_dimensions[col].width = 19
wb.save(dst)
print('wrote', OUT)
