"""Validation statistics requested in review (2026-12-11): kappa next to percent agreement,
95% CIs (incl. the neck pain F1 on n = 38), and accuracy of detecting whether a feature is documented.

A. Model vs expert, 278 held-out notes (same reference/model/ids as per_feature_accuracy.py)
   1. Documentation detection: does the model record a value when the expert did?
      sensitivity, specificity, % agreement, Cohen's kappa
   2. Value agreement among notes where both recorded a value: % agreement, kappa, F1
   3. Strict F1 (blank counted as negative), as in the earlier table
B. Expert vs expert, re-annotated subset (inter_evaluator/inter_eval/<id>_1 vs <id>_2; 49 pairs incl. the
   three files named <id>._2.txt). Severity words (mild/moderate/severe) count as present.
   documentation agreement + kappa; value agreement + kappa among notes where both recorded

PABAK = prevalence- and bias-adjusted kappa (2 x agreement - 1), shown because kappa is unstable when
nearly all values are positive. CIs: Wilson for proportions (and PABAK); percentile bootstrap over notes (2000) for kappa and F1.
Output: validation_kappa_ci.csv
"""
import os, re, csv
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.environ.get('TMD_ROOT', 'data')  # folder holding the private inputs (see README)
TRUE = {'true', 'yes', '1', 'trhe'}; FALSE = {'false', 'fa;se', 'fasle', 'flase', 'no', '0'}
SEED, NB = 20261211, 2000


def load(p):
    d = {}
    for l in open(p, errors='ignore'):
        if ':' in l:
            k, v = l.split(':', 1); d[k.strip()] = v.strip().lower()
    return d


def norm(v):
    v = str(v).strip().lower(); return 'unknown' if v in ('nan', '', 'none') else re.sub(r'\.0$', '', v)


SEVERITY = {'mild', 'moderate', 'severe'}          # e.g. muscle symptoms 'mild' = present
binv = lambda v: 1 if (v in TRUE or v in SEVERITY) else (0 if v in FALSE else None)


def rating_any(v):
    try:
        return int(float(re.findall(r'[\d.]+', v)[0]) >= 1)
    except Exception:
        return None


FEATS = [('Neck pain', 'neck_pain_present', binv), ('Muscle symptoms', 'muscle_symptoms_present', binv),
         ('TMJ pain (score >=1)', 'tmj_pain_rating', rating_any), ('Tinnitus', 'tinnitus_present', binv),
         ('Vertigo', 'vertigo_present', binv), ('Earache', 'earache_present', binv),
         ('Hearing loss', 'hearing_loss_present', binv)]


def wilson(k, n, z=1.96):
    if n == 0:
        return np.nan, np.nan
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def kappa(a, b):
    a, b = np.asarray(a), np.asarray(b)
    if len(a) == 0:
        return np.nan
    po = np.mean(a == b)
    pe = sum(np.mean(a == l) * np.mean(b == l) for l in np.union1d(a, b))
    return np.nan if pe == 1 else (po - pe) / (1 - pe)


def f1(g, p):
    g, p = np.asarray(g), np.asarray(p)
    tp = np.sum((g == 1) & (p == 1)); fp = np.sum((g != 1) & (p == 1)); fn = np.sum((g == 1) & (p != 1))
    return np.nan if tp == 0 else 2 * tp / (2 * tp + fp + fn)


def boot(fn, *arrs):
    rng = np.random.default_rng(SEED); n = len(arrs[0]); out = []
    for _ in range(NB):
        i = rng.integers(0, n, n); out.append(fn(*[a[i] for a in arrs]))
    out = np.array(out, float); out = out[~np.isnan(out)]
    return (np.nan, np.nan) if len(out) < NB / 2 else tuple(np.percentile(out, [2.5, 97.5]))


def fmt(x, lo, hi, d=2):
    return f'{x:.{d}f} ({lo:.{d}f}-{hi:.{d}f})' if not np.isnan(x) else 'n/a'


def pct(k, n):
    lo, hi = wilson(k, n); return f'{100*k/n:.1f} ({100*lo:.1f}-{100*hi:.1f})' if n else 'n/a'


def compare(G, P):
    """G, P: lists of 1/0/None (None = not recorded). Returns dict of formatted stats."""
    G = np.array([np.nan if g is None else g for g in G], float)
    P = np.array([np.nan if p is None else p for p in P], float)
    dg, dp = ~np.isnan(G), ~np.isnan(P)
    n = len(G)
    # 1. documentation detection
    sens_k, sens_n = int(np.sum(dg & dp)), int(dg.sum())
    spec_k, spec_n = int(np.sum(~dg & ~dp)), int((~dg).sum())
    agr = int(np.sum(dg == dp))
    kd = kappa(dg, dp); kd_ci = boot(kappa, dg, dp)
    # 2. value agreement where both recorded
    both = dg & dp
    gb, pb = G[both], P[both]
    va = int(np.sum(gb == pb)); nb = int(both.sum())
    kv = kappa(gb, pb); kv_ci = boot(kappa, gb, pb) if nb else (np.nan, np.nan)
    fv = f1(gb, pb); fv_ci = boot(f1, gb, pb) if nb else (np.nan, np.nan)
    # 3. strict F1, blank = negative
    gs, ps = np.nan_to_num(G, nan=0), np.nan_to_num(P, nan=0)
    fs = f1(gs, ps); fs_ci = boot(f1, gs, ps)
    return {
        'n notes': n,
        'Documented by reference, n': sens_n,
        'Documentation: sensitivity % (95% CI)': pct(sens_k, sens_n),
        'Documentation: specificity % (95% CI)': pct(spec_k, spec_n),
        'Documentation: agreement % (95% CI)': pct(agr, n),
        'Documentation: kappa (95% CI)': fmt(kd, *kd_ci),
        'n both recorded': nb,
        'Value: agreement % (95% CI)': pct(va, nb),
        'Value: kappa (95% CI)': fmt(kv, *kv_ci),
        'Value: PABAK (95% CI)': fmt(2 * va / nb - 1, *(2 * np.array(wilson(va, nb)) - 1)) if nb else 'n/a',
        'Value: F1 (95% CI)': fmt(fv, *fv_ci),
        'Value: positives (reference)': int(np.sum(gb == 1)), 'Value: negatives (reference)': int(np.sum(gb == 0)),
        'Strict F1, blank = negative (95% CI)': fmt(fs, *fs_ci),
    }


def main():
    df = pd.read_excel(os.path.join(R, 'tmd_audit', 'holdout', 'Table_ModelOutput_1401patients_46features.xlsx')).set_index('patient_id')
    held = {re.match(r'(B\d+)', f).group(1) for f in os.listdir(os.path.join(R, 'pred_1600_raw'))}
    ids = sorted(i for i in held if i in df.index and os.path.exists(os.path.join(R, 'output_1600_raw', f'{i}.txt')))
    rows = []
    for name, k, fn in FEATS:
        G = [fn(load(os.path.join(R, 'output_1600_raw', f'{i}.txt')).get(k, 'unknown')) for i in ids]
        P = [fn(norm(df.loc[i, k])) for i in ids]
        rows.append({'Comparison': 'Model vs expert (held-out)', 'Feature': name, **compare(G, P)})
    ie = os.path.join(R, 'inter_evaluator', 'inter_eval')
    # file names: B001_1.txt / B001_2.txt; three second files carry a stray dot before the underscore
    files = {}
    for f in os.listdir(ie):
        m = re.match(r'(B\d+)\.?_([12])\.txt$', f)
        if m:
            files.setdefault(m.group(1), {})[m.group(2)] = os.path.join(ie, f)
    pairs = sorted(i for i, v in files.items() if '1' in v and '2' in v)
    print(f'expert re-annotation: {len(pairs)} paired notes')
    for name, k, fn in FEATS:
        G = [fn(load(files[i]['1']).get(k, 'unknown')) for i in pairs]
        P = [fn(load(files[i]['2']).get(k, 'unknown')) for i in pairs]
        rows.append({'Comparison': 'Expert 1 vs expert 2 (re-annotation)', 'Feature': name, **compare(G, P)})
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(HERE, 'validation_kappa_ci.csv'), index=False)
    pd.set_option('display.width', 250); pd.set_option('display.max_columns', 30)
    for comp, g in out.groupby('Comparison', sort=False):
        print('\n==', comp, f'(n = {g["n notes"].iloc[0]} notes)')
        print(g.drop(columns=['Comparison', 'n notes']).set_index('Feature').T.to_string())


if __name__ == '__main__':
    main()
