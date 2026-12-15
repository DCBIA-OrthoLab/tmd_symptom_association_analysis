#!/usr/bin/env python3
"""
Communications Medicine revision: multivariable models and robustness checks.

B1  Neck pain ~ muscle symptoms + TMJ pain (any) + age + sex   (Firth logistic, matched n=257)
B2  Otologic pair x sex interaction, age-adjusted (Firth), all 13 originally tested pairs,
    combined permutation test across the three otologic pairs, blanket-negation check,
    mixed-pronoun sensitivity
B3  Sex- and age-adjusted prevalence (Firth logistic) and severity (ordinal logistic),
    complete-case + multiple imputation of age
B4  Quick checks: Spearman-Brown split-half, permutation tests of female-vs-male V
C   Bootstrap stability of the hierarchical clustering

Reuses load_cohort / clean / to_binary / cramers_v from the published tmd_analysis.py,
so variable coding is identical to the manuscript.

Usage: python revision_analyses.py --data <xlsx> --pronouns <csv> --out output [--nboot 2000]
"""
import argparse, itertools, json, os, time
import numpy as np
import pandas as pd
from scipy import stats
from scipy.cluster.hierarchy import linkage, fcluster, cophenet
from scipy.spatial.distance import squareform
from sklearn.metrics import adjusted_rand_score
from statsmodels.miscmodels.ordinal_model import OrderedModel

import tmd_analysis as T
import stats_lib as S

SEED = 20261116
OTO = ['tinnitus_present', 'vertigo_present', 'earache_present', 'hearing_loss_present']
NICE = {
    'neck_pain_present': 'Neck pain', 'muscle_symptoms_present': 'Muscle symptoms',
    'tmj_pain_rating': 'TMJ pain rating', 'tmj_pain_any': 'TMJ pain (any, score >= 1)',
    'tinnitus_present': 'Tinnitus', 'vertigo_present': 'Vertigo', 'earache_present': 'Earache',
    'hearing_loss_present': 'Hearing loss', 'sleep_apnea_diagnosed': 'Sleep apnea',
    'airway_obstruction_present': 'Airway obstruction', 'headache_intensity': 'Headache intensity',
    'disability_rating': 'Disability rating', 'diet_score': 'Diet score',
    'jaw_function_score': 'Jaw function score', 'average_daily_pain_intensity': 'Average daily pain intensity',
    'jaw_clicking': 'Jaw clicking', 'jaw_crepitus': 'Jaw crepitus', 'muscle_pain_score': 'Muscle pain score',
    'headache_frequency': 'Headache frequency',
}
nice = lambda f: NICE.get(f, f)


def fmt_or(r):
    return f"{r['OR']:.2f} ({r['CI_low']:.2f}-{r['CI_high']:.2f})"


def pfmt(p):
    return '<0.0001' if p < 1e-4 else f'{p:.4f}'


# =============================================================================
DERIVED = ['n_documented', 'male', 'age10', 'age_20_39', 'age_40_59', 'mixed_pronoun']


def feats_of(df):
    return [f for f in T.analysis_features(df) if f not in DERIVED]


def build(df):
    """Common derived columns."""
    feats46 = [c for c in df.columns if c not in
               ['patient_id', 'patient_age', 'age', 'category', 'male_pronoun_count',
                'female_pronoun_count', 'sex', 'age_group']]
    df['n_documented'] = sum(T.clean(df[c]).notna().astype(int) for c in feats46)
    df['male'] = (df['sex'] == 'M').astype(float).where(df['sex'].notna())
    df['age10'] = df['age'] / 10.0
    df['age_20_39'] = (df['age_group'] == '20-39').astype(float).where(df['age'].notna())
    df['age_40_59'] = (df['age_group'] == '40-59').astype(float).where(df['age'].notna())
    df['mixed_pronoun'] = (df['male_pronoun_count'] > 0) & (df['female_pronoun_count'] > 0)
    return df


# =============================================================================
# B1  neck pain model
# =============================================================================
def b1_neck(df, P, out, nboot):
    P('\n' + '=' * 78); P('B1  NECK PAIN: muscle symptoms vs TMJ pain, adjusted (Firth logistic)'); P('=' * 78)
    d = pd.DataFrame({
        'neck': T.to_binary(df['neck_pain_present'], ''),
        'muscle': T.to_binary(df['muscle_symptoms_present'], ''),
        'tmj_any': T.to_binary(df['tmj_pain_rating'], ''),
        'tmj_score': pd.to_numeric(T.clean(df['tmj_pain_rating']), errors='coerce'),
        'age10': df['age10'], 'male': df['male'], 'ndoc5': df['n_documented'] / 5.0,
    })
    m = d.dropna(subset=['neck', 'muscle', 'tmj_any'])
    P(f'  matched sample (all three documented): n = {len(m)}')
    P('  cross-tab neck pain by muscle symptoms x TMJ pain (any):')
    ct = pd.crosstab([m.muscle, m.tmj_any], m.neck)
    for idx, r in ct.iterrows():
        P(f'     muscle={int(idx[0])} tmj_any={int(idx[1])}:  neck absent {int(r.get(0.0, 0)):4d}  neck present {int(r.get(1.0, 0)):4d}')

    specs = [
        ('M0 crude', ['muscle', 'tmj_any'], False),
        ('M1 + age + sex (primary)', ['muscle', 'tmj_any', 'age10', 'male'], False),
        ('M2 + documentation (n features/5)', ['muscle', 'tmj_any', 'age10', 'male', 'ndoc5'], False),
        ('M3 TMJ pain as 0-10 score', ['muscle', 'tmj_score', 'age10', 'male'], False),
    ]
    rows = []
    for name, cov, _ in specs:
        s = m.dropna(subset=cov)
        X = S.design(s, {c: s[c] for c in cov})
        tab, full = S.firth_table(X, s['neck'].values)
        tab.insert(0, 'model', name); tab.insert(1, 'n', len(s))
        rows.append(tab)
        P(f'\n  {name}  (n = {len(s)})')
        for _, r in tab.iterrows():
            P(f'     {r.term:10}  OR {fmt_or(r):24}  p {pfmt(r.p)}')
    res = pd.concat(rows, ignore_index=True)

    # bootstrap CI for logOR(muscle) - logOR(tmj_any) in M1
    cov = ['muscle', 'tmj_any', 'age10', 'male']
    s = m.dropna(subset=cov).reset_index(drop=True)
    X = S.design(s, {c: s[c] for c in cov}).values; y = s['neck'].values
    full = S.firth_fit(X, y)
    obs = full['beta'][1] - full['beta'][2]
    rng = np.random.default_rng(SEED)
    diffs = []
    for _ in range(nboot):
        i = rng.integers(0, len(s), len(s))
        f = S.firth_fit(X[i], y[i])
        diffs.append(f['beta'][1] - f['beta'][2])
    diffs = np.array(diffs)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    P(f'\n  M1 difference in log OR (muscle - TMJ any): {obs:.3f}  ratio of ORs {np.exp(obs):.2f}'
      f'  bootstrap 95% CI {np.exp(lo):.2f}-{np.exp(hi):.2f} (log {lo:.3f} to {hi:.3f});'
      f'  resamples <= 0: {(diffs <= 0).sum()}/{nboot}')
    # profile CI of the same contrast
    c = np.zeros(X.shape[1]); c[1], c[2] = 1, -1
    b, plo, phi, pp = S.firth_contrast(X, y, c)
    P(f'  profile-likelihood: ratio of ORs {np.exp(b):.2f} (95% CI {np.exp(plo):.2f}-{np.exp(phi):.2f}), PLR p {pfmt(pp)}')
    res.to_csv(os.path.join(out, 'B1_neck_pain_models.csv'), index=False)
    return dict(n=len(m), diff_logOR=obs, boot_ci=(lo, hi), ratio_OR=np.exp(obs),
                ratio_ci_profile=(np.exp(plo), np.exp(phi)), p_contrast=pp)


# =============================================================================
# B2  otologic sex interaction
# =============================================================================
def interaction_model(sub, a, b, adjust_age=True):
    """a ~ b + male + b:male (+ age10). Returns dict with sex-specific ORs + interaction."""
    cols = {'b': T.to_binary(sub[b], ''), 'male': sub['male']}
    if adjust_age:
        cols['age10'] = sub['age10']
    s = pd.DataFrame({'a': T.to_binary(sub[a], ''), **cols}).dropna()
    s['bxmale'] = s['b'] * s['male']
    names = ['b', 'male', 'bxmale'] + (['age10'] if adjust_age else [])
    X = S.design(s, {c: s[c] for c in names}).values; y = s['a'].values
    full = S.firth_fit(X, y)
    jb, ji = 1, 3
    bF, loF, hiF = S.firth_profile_ci(X, y, jb, full)
    c = np.zeros(X.shape[1]); c[jb] = 1; c[ji] = 1
    bM, loM, hiM, _ = S.firth_contrast(X, y, c)
    bI, loI, hiI = S.firth_profile_ci(X, y, ji, full)
    _, pI = S.firth_lrt(X, y, [ji], full)
    return dict(n=len(s), n_F=int((s.male == 0).sum()), n_M=int((s.male == 1).sum()),
                OR_F=np.exp(bF), OR_F_lo=np.exp(loF), OR_F_hi=np.exp(hiF),
                OR_M=np.exp(bM), OR_M_lo=np.exp(loM), OR_M_hi=np.exp(hiM),
                ratio_M_over_F=np.exp(bI), ratio_lo=np.exp(loI), ratio_hi=np.exp(hiI),
                p_interaction=pI, beta_int=full['beta'][ji], se_int=full['se'][ji])


def b2_sex(df, P, out, nperm, nimp):
    P('\n' + '=' * 78); P('B2  SEX x SYMPTOM-PAIR INTERACTION (Firth logistic, age-adjusted)'); P('=' * 78)
    orig = pd.read_csv(os.path.join(os.path.dirname(os.path.abspath(T.__file__)), 'sex_interaction_all_pairs.csv')) \
        if os.path.exists(os.path.join(os.path.dirname(os.path.abspath(T.__file__)), 'sex_interaction_all_pairs.csv')) else None
    feats = feats_of(df)
    bin_feats = [f for f in feats if set(map(str, T.clean(df[f]).dropna().unique())) <= {'true', 'false'}]
    tested = T.interaction_by_sex(df, list(itertools.combinations(bin_feats, 2))).dropna(subset=['interaction_p'])
    pairs = [tuple(p.split(' x ')) for p in tested['pair']]
    # outcome convention for the three otologic pairs as proposed: earache ~ vertigo, earache ~ tinnitus, vertigo ~ tinnitus
    preferred = {frozenset(('earache_present', 'vertigo_present')): ('earache_present', 'vertigo_present'),
                 frozenset(('earache_present', 'tinnitus_present')): ('earache_present', 'tinnitus_present'),
                 frozenset(('tinnitus_present', 'vertigo_present')): ('vertigo_present', 'tinnitus_present')}
    pairs = [preferred.get(frozenset(p), p) for p in pairs]
    P(f'  family: the {len(pairs)} pairs tested in the manuscript; Bonferroni threshold p < {0.05/len(pairs):.4f}')
    base = df[df.sex.notna()]
    rows = []
    for a, b in pairs:
        r0 = tested[tested.pair.isin([f'{a} x {b}', f'{b} x {a}'])].iloc[0]
        un = interaction_model(base, a, b, adjust_age=False)
        ad = interaction_model(base[base.age.notna()], a, b, adjust_age=True)
        rows.append(dict(outcome=nice(a), predictor=nice(b),
                         orig_OR_F=r0.or_female, orig_OR_M=r0.or_male, orig_p=r0.interaction_p,
                         firth_unadj_OR_F=un['OR_F'], firth_unadj_OR_M=un['OR_M'], firth_unadj_p=un['p_interaction'],
                         n_adj=ad['n'], n_F=ad['n_F'], n_M=ad['n_M'],
                         adj_OR_F=ad['OR_F'], adj_OR_F_lo=ad['OR_F_lo'], adj_OR_F_hi=ad['OR_F_hi'],
                         adj_OR_M=ad['OR_M'], adj_OR_M_lo=ad['OR_M_lo'], adj_OR_M_hi=ad['OR_M_hi'],
                         ratio_M_over_F=ad['ratio_M_over_F'], ratio_lo=ad['ratio_lo'], ratio_hi=ad['ratio_hi'],
                         adj_p_interaction=ad['p_interaction']))
    R = pd.DataFrame(rows).sort_values('adj_p_interaction').reset_index(drop=True)
    R['bonferroni_sig'] = R['adj_p_interaction'] < 0.05 / len(pairs)
    R['holm_p'] = np.minimum(1, np.maximum.accumulate(R['adj_p_interaction'] * (len(R) - np.arange(len(R)))))
    for _, r in R.iterrows():
        P(f'  {r.outcome:16} ~ {r.predictor:16} n={r.n_adj:4d} (M {r.n_M:3d})  '
          f'OR_F {r.adj_OR_F:5.2f} ({r.adj_OR_F_lo:.2f}-{r.adj_OR_F_hi:.2f})  '
          f'OR_M {r.adj_OR_M:6.2f} ({r.adj_OR_M_lo:.2f}-{r.adj_OR_M_hi:.2f})  '
          f'p_int {pfmt(r.adj_p_interaction)} {"*" if r.bonferroni_sig else ""}   [orig p {pfmt(r.orig_p)}, Firth-unadj p {pfmt(r.firth_unadj_p)}]')
    R.to_csv(os.path.join(out, 'B2_sex_interaction_adjusted.csv'), index=False)

    oto_pairs = [('earache_present', 'vertigo_present'), ('earache_present', 'tinnitus_present'),
                 ('vertigo_present', 'tinnitus_present')]

    # --- combined permutation test across the three otologic pairs (sex permuted within age group)
    P('\n  Combined test, three otologic pairs (statistic = sum of age-adjusted interaction log ORs;')
    P('  sex labels permuted within age groups, so the age-sex imbalance is preserved):')
    sub = base[base.age.notna()].copy().reset_index(drop=True)
    pre = {}
    for a, b in oto_pairs:
        s = pd.DataFrame({'a': T.to_binary(sub[a], ''), 'b': T.to_binary(sub[b], ''),
                          'age10': sub['age10'], 'male': sub['male'], 'grp': sub['age_group'].astype(str)}).dropna()
        pre[(a, b)] = s

    def stat(perm_map=None):
        tot = 0.0
        for k, s in pre.items():
            male = s['male'].values if perm_map is None else perm_map[s.index.values]
            X = np.column_stack([np.ones(len(s)), s.b, male, s.b * male, s.age10])
            tot += S.firth_fit(X, s['a'].values)['beta'][3]
        return tot
    obs = stat()
    rng = np.random.default_rng(SEED + 1)
    grp = sub['age_group'].astype(str).values; male_all = sub['male'].values
    null = []
    for _ in range(nperm):
        pm = male_all.copy()
        for g in np.unique(grp):
            ix = np.flatnonzero(grp == g); pm[ix] = rng.permutation(pm[ix])
        null.append(stat(pm))
    null = np.array(null)
    p_comb = (1 + (null >= obs).sum()) / (1 + nperm)
    P(f'     observed sum {obs:.3f}; one-sided permutation p = {p_comb:.4f}; two-sided p = '
      f'{(1 + (np.abs(null) >= abs(obs)).sum()) / (1 + nperm):.4f}  ({nperm} permutations)')

    # --- mixed-pronoun sensitivity
    P('\n  Sensitivity: excluding the records with both male and female pronouns:')
    clean_sub = base[(~base.mixed_pronoun) & base.age.notna()]
    P(f'     excluded {int(base.mixed_pronoun.sum())} records; remaining with age {len(clean_sub)}')
    sens = []
    for a, b in oto_pairs:
        r = interaction_model(clean_sub, a, b)
        sens.append(dict(outcome=nice(a), predictor=nice(b), **{k: r[k] for k in
                    ['n', 'n_M', 'OR_F', 'OR_M', 'ratio_M_over_F', 'ratio_lo', 'ratio_hi', 'p_interaction']}))
        P(f'     {nice(a):8} ~ {nice(b):9}  OR_F {r["OR_F"]:.2f}  OR_M {r["OR_M"]:.2f}  p_int {pfmt(r["p_interaction"])}')
    pd.DataFrame(sens).to_csv(os.path.join(out, 'B2_sensitivity_no_mixed_pronouns.csv'), index=False)

    # --- multiple imputation of age (all sexed patients)
    P(f'\n  Sensitivity: age multiply imputed (PMM, m={nimp}) instead of complete cases:')
    mi_rows = []
    for a, b in oto_pairs:
        s = pd.DataFrame({'a': T.to_binary(base[a], ''), 'b': T.to_binary(base[b], ''),
                          'male': base['male'], 'age': base['age'], 'ndoc': base['n_documented']}).dropna(subset=['a', 'b', 'male'])
        imps = S.pmm_impute_age(s, ['a', 'b', 'male', 'ndoc'], m=nimp, seed=SEED)
        ests, ses = [], []
        for ag in imps:
            X = np.column_stack([np.ones(len(s)), s.b, s.male, s.b * s.male, ag / 10])
            f = S.firth_fit(X, s['a'].values); ests.append(f['beta'][3]); ses.append(f['se'][3])
        q, se, lo, hi, p = S.rubin(ests, ses)
        mi_rows.append(dict(outcome=nice(a), predictor=nice(b), n=len(s), n_age_imputed=int(s.age.isna().sum()),
                            ratio_M_over_F=np.exp(q), lo=np.exp(lo), hi=np.exp(hi), p=p))
        P(f'     {nice(a):8} ~ {nice(b):9} n={len(s)} ({int(s.age.isna().sum())} imputed)  ratio of ORs M/F '
          f'{np.exp(q):.2f} ({np.exp(lo):.2f}-{np.exp(hi):.2f})  p {pfmt(p)}')
    pd.DataFrame(mi_rows).to_csv(os.path.join(out, 'B2_sensitivity_MI_age.csv'), index=False)

    # --- blanket negation check
    P('\n  Blanket-negation check (were all ear features coded absent together?):')
    ear = pd.DataFrame({f: T.to_binary(base[f], '') for f in OTO[:3]}); ear['sex'] = base['sex']
    full3 = ear.dropna()
    allneg = (full3[OTO[:3]].sum(1) == 0)
    allpos = (full3[OTO[:3]].sum(1) == 3)
    bn = []
    for sx in ['F', 'M']:
        g = full3[full3.sex == sx]
        exp_neg = np.prod([(1 - g[f]).mean() for f in OTO[:3]])
        bn.append(dict(sex=sx, n_all_three_documented=len(g), pct_all_absent=100 * allneg[g.index].mean(),
                       pct_all_absent_if_independent=100 * exp_neg, pct_all_present=100 * allpos[g.index].mean()))
        P(f'     {sx}: {len(g)} patients with tinnitus, vertigo, earache all documented; all three absent '
          f'{100*allneg[g.index].mean():.1f}% (expected if independent {100*exp_neg:.1f}%); all present {100*allpos[g.index].mean():.1f}%')
    tab = pd.crosstab(full3.sex, allneg)
    p_bn = stats.fisher_exact(tab.values)[1]
    P(f'     difference in all-absent proportion F vs M: Fisher p {pfmt(p_bn)}')
    # sensitivity: drop patients in whom all four ear features were documented and all absent
    # in the SAME record pattern is indistinguishable from true absence, so instead test whether the
    # interaction survives restricting to patients with at least one positive ear feature OR an explicit
    # partial pattern -> not identifiable; report descriptively only.
    pd.DataFrame(bn).to_csv(os.path.join(out, 'B2_blanket_negation_check.csv'), index=False)
    return dict(table=R, p_combined=p_comb, obs_sum=obs)


# =============================================================================
# B3  adjusted prevalence and severity
# =============================================================================
BIN = ['neck_pain_present', 'muscle_symptoms_present', 'tinnitus_present', 'vertigo_present',
       'earache_present', 'hearing_loss_present', 'sleep_apnea_diagnosed', 'airway_obstruction_present']
ORD = ['tmj_pain_rating', 'headache_intensity', 'disability_rating', 'diet_score',
       'jaw_function_score', 'average_daily_pain_intensity']
CAT = ['jaw_clicking', 'jaw_crepitus', 'muscle_pain_score', 'headache_frequency']


def ordinal_fit(y, Xdf):
    yy = pd.Series(pd.Categorical(y, ordered=True))
    mod = OrderedModel(yy, Xdf.reset_index(drop=True), distr='logit')
    r = mod.fit(method='bfgs', disp=False, maxiter=2000)
    k = Xdf.shape[1]
    return r.params.values[:k], r.bse.values[:k], r.pvalues.values[:k]


def b3_prevalence(df, P, out, nimp):
    P('\n' + '=' * 78); P('B3  SEX- AND AGE-ADJUSTED PREVALENCE AND SEVERITY'); P('=' * 78)
    P('  binary / documentation outcomes: Firth logistic ~ male + age 20-39 + age 40-59 (ref 12-19)')
    P('  0-10 scores: proportional-odds (ordinal logistic) with the same covariates')
    P('  OR > 1 = higher odds in men / in the older group.  Bonferroni threshold p < 0.0028 (18 features)')
    base = df[df.sex.notna()]
    cc = base[base.age.notna()]
    rows = []
    terms = ['male', 'age_20_39', 'age_40_59']
    for f in BIN + CAT + ORD:
        kind = 'binary' if f in BIN else ('documented' if f in CAT else 'ordinal')
        if kind == 'binary':
            y = T.to_binary(cc[f], '')
        elif kind == 'documented':
            y = T.clean(cc[f]).notna().astype(float)
        else:
            y = pd.to_numeric(T.clean(cc[f]), errors='coerce')
        s = cc.assign(y=y).dropna(subset=['y'])
        if kind == 'ordinal':
            b, se, p = ordinal_fit(s['y'].astype(int).values, s[terms])
            tab = pd.DataFrame(dict(term=terms, OR=np.exp(b), CI_low=np.exp(b - 1.96 * se),
                                    CI_high=np.exp(b + 1.96 * se), p=p))
        else:
            X = S.design(s, {t: s[t] for t in terms})
            tab, _ = S.firth_table(X, s['y'].values)
        r = dict(feature=nice(f), kind=kind, n=len(s))
        for _, t in tab.iterrows():
            r[f'{t.term}_OR'] = t.OR; r[f'{t.term}_lo'] = t.CI_low; r[f'{t.term}_hi'] = t.CI_high; r[f'{t.term}_p'] = t.p
        # unadjusted sex OR for comparison
        if kind == 'ordinal':
            b0, se0, p0 = ordinal_fit(s['y'].astype(int).values, s[['male']])
            r['male_unadj_OR'] = np.exp(b0[0])
        else:
            X0 = S.design(s, {'male': s['male']}).values
            r['male_unadj_OR'] = np.exp(S.firth_fit(X0, s['y'].values)['beta'][1])
        # joint test for age (2 df)
        if kind != 'ordinal':
            Xv = S.design(s, {t: s[t] for t in terms}).values
            _, r['age_joint_p'] = S.firth_lrt(Xv, s['y'].values, [2, 3])
        else:
            yy = pd.Series(pd.Categorical(s['y'].astype(int).values, ordered=True))
            rf = OrderedModel(yy, s[terms].reset_index(drop=True), distr='logit').fit(method='bfgs', disp=False, maxiter=2000)
            rr = OrderedModel(yy, s[['male']].reset_index(drop=True), distr='logit').fit(method='bfgs', disp=False, maxiter=2000)
            r['age_joint_p'] = float(stats.chi2.sf(2 * (rf.llf - rr.llf), 2))
        rows.append(r)
        P(f'  {nice(f):30} n={len(s):4d}  men vs women OR {r["male_OR"]:.2f} ({r["male_lo"]:.2f}-{r["male_hi"]:.2f}) '
          f'p {pfmt(r["male_p"])} [unadj {r["male_unadj_OR"]:.2f}] | 40-59 vs 12-19 OR {r["age_40_59_OR"]:.2f} '
          f'({r["age_40_59_lo"]:.2f}-{r["age_40_59_hi"]:.2f}); age joint p {pfmt(r["age_joint_p"])}')
    R = pd.DataFrame(rows)
    R.to_csv(os.path.join(out, 'B3_adjusted_prevalence_severity.csv'), index=False)

    # MI sensitivity for the sex effect (uses all 1,322 sexed patients)
    P(f'\n  Sensitivity: men-vs-women OR with age multiply imputed (PMM, m={nimp}), all sexed patients:')
    mi = []
    for f in BIN + CAT + ORD:
        kind = 'binary' if f in BIN else ('documented' if f in CAT else 'ordinal')
        y = T.to_binary(base[f], '') if kind == 'binary' else (
            T.clean(base[f]).notna().astype(float) if kind == 'documented'
            else pd.to_numeric(T.clean(base[f]), errors='coerce'))
        s = base.assign(y=y).dropna(subset=['y'])[['y', 'male', 'age', 'n_documented']]
        imps = S.pmm_impute_age(s, ['y', 'male', 'n_documented'], m=nimp, seed=SEED)
        ests, ses = [], []
        for ag in imps:
            g2 = ((ag >= 20) & (ag < 40)).astype(float); g3 = (ag >= 40).astype(float)
            if kind == 'ordinal':
                b, se, _ = ordinal_fit(s['y'].astype(int).values,
                                       pd.DataFrame({'male': s.male.values, 'a2': g2, 'a3': g3}))
                ests.append(b[0]); ses.append(se[0])
            else:
                X = np.column_stack([np.ones(len(s)), s.male, g2, g3])
                ff = S.firth_fit(X, s['y'].values); ests.append(ff['beta'][1]); ses.append(ff['se'][1])
        q, se, lo, hi, p = S.rubin(ests, ses)
        mi.append(dict(feature=nice(f), n=len(s), n_age_imputed=int(s.age.isna().sum()),
                       male_OR=np.exp(q), lo=np.exp(lo), hi=np.exp(hi), p=p))
        P(f'     {nice(f):30} n={len(s):4d} ({int(s.age.isna().sum())} imputed)  OR {np.exp(q):.2f} '
          f'({np.exp(lo):.2f}-{np.exp(hi):.2f}) p {pfmt(p)}')
    pd.DataFrame(mi).to_csv(os.path.join(out, 'B3_sensitivity_MI_age.csv'), index=False)
    return R


# =============================================================================
# B4  quick checks
# =============================================================================
def b4_checks(df, P, out, nperm):
    P('\n' + '=' * 78); P('B4  QUICK CHECKS'); P('=' * 78)
    halves = {'12-19': 0.455, '20-39': 0.476, '40-59': 0.489}
    sb = {g: 2 * r / (1 + r) for g, r in halves.items()}
    P('  Spearman-Brown corrected split-half reference (full-size groups):')
    for g in halves:
        P(f'     {g}: {halves[g]:.3f} -> {sb[g]:.3f}')
    r = 0.474
    P(f'     mean {r:.3f} -> {2*r/(1+r):.3f}   (observed between-age correlations 12-19 vs 40-59 = 0.616)')

    P('\n  Permutation test of female-vs-male Cramer\'s V differences (sex labels permuted, '
      f'{nperm} permutations; two-sided):')
    base = df[df.sex.notna()].reset_index(drop=True)
    pairs = [('neck_pain_present', 'muscle_symptoms_present'), ('neck_pain_present', 'tmj_pain_rating'),
             ('neck_pain_present', 'jaw_function_score'), ('neck_pain_present', 'diet_score'),
             ('neck_pain_present', 'earache_present'),
             ('tinnitus_present', 'vertigo_present'), ('vertigo_present', 'earache_present'),
             ('tinnitus_present', 'earache_present')]
    feats = sorted({f for p in pairs for f in p})
    C = S.code_features(base, feats, T.clean); FV = S.FastV(C)
    male = (base.sex == 'M').values
    rng = np.random.default_rng(SEED + 2)
    rows = []
    perms = [rng.permutation(male) for _ in range(nperm)]
    for a, b in pairs:
        ia, ib = feats.index(a), feats.index(b)
        vF, nF = FV.v(np.flatnonzero(~male), ia, ib); vM, nM = FV.v(np.flatnonzero(male), ia, ib)
        obs = vF - vM
        null = []
        for pm in perms:
            x = FV.v(np.flatnonzero(~pm), ia, ib)[0] - FV.v(np.flatnonzero(pm), ia, ib)[0]
            null.append(x)
        null = np.array([x for x in null if np.isfinite(x)])
        p = (1 + (np.abs(null - null.mean()) >= abs(obs - null.mean())).sum()) / (1 + len(null))
        rows.append(dict(pair=f'{nice(a)} - {nice(b)}', V_F=vF, n_F=nF, V_M=vM, n_M=nM, diff=obs,
                         null_mean=null.mean(), p_perm=p))
        P(f'     {nice(a)+" - "+nice(b):36} V_F {vF:.3f} (n {nF:3d})  V_M {vM:.3f} (n {nM:3d})  '
          f'diff {obs:+.3f}  null mean {null.mean():+.3f}  p {p:.4f}')
    R = pd.DataFrame(rows)
    R['holm_p'] = np.nan
    o = R['p_perm'].sort_values().index
    R.loc[o, 'holm_p'] = np.minimum(1, np.maximum.accumulate(R.loc[o, 'p_perm'].values * (len(R) - np.arange(len(R)))))
    R.to_csv(os.path.join(out, 'B4_sex_V_permutation.csv'), index=False)
    n_neck_m = R[R.pair.str.startswith('Neck pain')]['n_M']
    P(f'\n  Men contributing to neck-pain pairs above: {int(n_neck_m.min())} to {int(n_neck_m.max())}')
    return R, sb


# =============================================================================
# C  bootstrap stability of clustering
# =============================================================================
def c_cluster_stability(df, P, out, nboot):
    P('\n' + '=' * 78); P('C  BOOTSTRAP STABILITY OF HIERARCHICAL CLUSTERING'); P('=' * 78)
    df = df.reset_index(drop=True)
    feats = feats_of(df)
    V0, N0, _ = T.association_matrix(df, feats)
    ref = T.cluster_structure(V0, N0)
    ok = ref['features']
    P(f'  features clustered: {len(ok)} (same selection rule as the manuscript); '
      f'reference cophenetic {ref["cophenetic"]:.3f}')
    C = S.code_features(df, ok, T.clean); FV = S.FastV(C)

    def cluster(V):
        Vd = pd.DataFrame(V, index=ok, columns=ok)
        Vd = Vd.fillna(Vd.where(~np.eye(len(ok), dtype=bool)).stack().median())
        D = 1 - Vd.values; np.fill_diagonal(D, 0); D = np.clip((D + D.T) / 2, 0, None)
        cond = squareform(D, checks=False)
        Z = linkage(cond, 'average')
        return Z, cophenet(Z, cond)[0]

    Vfull, _ = FV.matrix(np.arange(len(df)), ok)
    Z0, coph0 = cluster(Vfull)
    ks = range(2, 7)
    ref_lab = {k: fcluster(Z0, k, 'maxclust') for k in ks}
    oto = [f for f in OTO if f in ok]
    oi = [ok.index(f) for f in oto]

    rng = np.random.default_rng(SEED + 3)
    ari = {k: [] for k in ks}; coph = []
    co = {k: np.zeros((len(ok), len(ok))) for k in ks}
    jac = {k: {c: [] for c in np.unique(ref_lab[k])} for k in ks}
    oto_together = {k: 0 for k in ks}; oto_alone = {k: 0 for k in ks}
    t0 = time.time()
    for bi in range(nboot):
        rows = rng.integers(0, len(df), len(df))
        Vb, _ = FV.matrix(rows, ok)
        Zb, cb = cluster(Vb); coph.append(cb)
        for k in ks:
            lab = fcluster(Zb, k, 'maxclust')
            ari[k].append(adjusted_rand_score(ref_lab[k], lab))
            co[k] += (lab[:, None] == lab[None, :])
            # Hennig-style Jaccard: best match of each reference cluster
            for c in jac[k]:
                A = set(np.flatnonzero(ref_lab[k] == c))
                best = max(len(A & set(np.flatnonzero(lab == d))) / len(A | set(np.flatnonzero(lab == d)))
                           for d in np.unique(lab))
                jac[k][c].append(best)
            ol = lab[oi]
            if len(set(ol)) == 1:
                oto_together[k] += 1
                if not any(lab[i] == ol[0] for i in range(len(ok)) if i not in oi):
                    oto_alone[k] += 1
        if bi == 9:
            P(f'  ({(time.time()-t0)/10:.2f} s per resample)')
    rows = []
    for k in ks:
        a = np.array(ari[k])
        rows.append(dict(k=k, ARI_median=np.median(a), ARI_q025=np.percentile(a, 2.5), ARI_q975=np.percentile(a, 97.5),
                         pct_otologic_same_cluster=100 * oto_together[k] / nboot,
                         pct_otologic_exclusive_cluster=100 * oto_alone[k] / nboot))
        P(f'  k={k}: ARI vs full-data partition median {np.median(a):.2f} (95% range {np.percentile(a,2.5):.2f}-'
          f'{np.percentile(a,97.5):.2f}); all 4 otologic features together {100*oto_together[k]/nboot:.1f}%; '
          f'otologic-only cluster {100*oto_alone[k]/nboot:.1f}%')
        for c, v in jac[k].items():
            mem = [nice(ok[i]) for i in np.flatnonzero(ref_lab[k] == c)]
            P(f'       cluster {c} (size {len(mem)}): mean Jaccard {np.mean(v):.2f}  '
              f'{"; ".join(mem) if len(mem) <= 6 else "; ".join(mem[:6]) + f"; ... (+{len(mem)-6})"}')
    coph = np.array(coph)
    P(f'  cophenetic correlation across resamples: median {np.median(coph):.3f} '
      f'(95% range {np.percentile(coph,2.5):.3f}-{np.percentile(coph,97.5):.3f})')
    pd.DataFrame(rows).to_csv(os.path.join(out, 'C_cluster_stability_summary.csv'), index=False)
    jrows = [dict(k=k, cluster=int(c), size=int((ref_lab[k] == c).sum()), mean_jaccard=np.mean(v),
                  members='; '.join(nice(ok[i]) for i in np.flatnonzero(ref_lab[k] == c)))
             for k in ks for c, v in jac[k].items()]
    pd.DataFrame(jrows).to_csv(os.path.join(out, 'C_cluster_jaccard.csv'), index=False)
    for k in ks:
        pd.DataFrame(co[k] / nboot, index=[nice(f) for f in ok], columns=[nice(f) for f in ok]) \
            .to_csv(os.path.join(out, f'C_coclustering_k{k}.csv'))
    # memberships of reference
    pd.DataFrame({f'k{k}': ref_lab[k] for k in ks}, index=[nice(f) for f in ok]) \
        .to_csv(os.path.join(out, 'C_reference_memberships.csv'))
    return pd.DataFrame(rows), Z0, ok, co


# =============================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True); ap.add_argument('--pronouns', required=True)
    ap.add_argument('--out', default='output')
    ap.add_argument('--nboot', type=int, default=2000)
    ap.add_argument('--nperm', type=int, default=2000)
    ap.add_argument('--nimp', type=int, default=20)
    ap.add_argument('--only', default='B1,B2,B3,B4,C')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    df, meta = T.load_cohort(a.data, a.pronouns)
    df = build(df.reset_index(drop=True))
    log = []
    P = lambda s: (print(s, flush=True), log.append(s))
    P(f'cohort {len(df)}; sex resolved {df.sex.notna().sum()}; age documented {df.age.notna().sum()}; '
      f'mixed-pronoun records {int(df.mixed_pronoun.sum())}')
    todo = a.only.split(',')
    summary = {}
    if 'B1' in todo: summary['B1'] = b1_neck(df, P, a.out, a.nboot)
    if 'B2' in todo: summary['B2'] = b2_sex(df, P, a.out, a.nperm, a.nimp)
    if 'B3' in todo: b3_prevalence(df, P, a.out, a.nimp)
    if 'B4' in todo: b4_checks(df, P, a.out, a.nperm)
    if 'C' in todo: c_cluster_stability(df, P, a.out, a.nboot)
    with open(os.path.join(a.out, f'results_{"_".join(todo)}.txt'), 'w') as fh:
        fh.write('\n'.join(log) + '\n')


if __name__ == '__main__':
    main()
