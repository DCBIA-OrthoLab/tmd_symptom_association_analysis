"""Shared helpers for the Communications Medicine revision analyses.

firth_fit / firth_profile : Firth penalised logistic regression (Heinze & Schemper 2002)
                            with penalised-likelihood-ratio tests and profile CIs,
                            matching the approach of R's logistf.
FastV                     : bias-corrected Cramer's V (Bergsma 2013) on integer-coded
                            features, numerically identical to tmd_analysis.cramers_v
                            but fast enough for bootstrap resampling.
pmm_impute_age            : predictive-mean-matching multiple imputation for age.
rubin                     : Rubin's rules pooling.
"""
import numpy as np
import pandas as pd
from scipy import stats, optimize
from scipy.special import expit


# ---------------------------------------------------------------- Firth logistic
def _pen_ll(X, y, beta, off, w=None):
    eta = X @ beta + off
    p = np.clip(expit(eta), 1e-12, 1 - 1e-12)
    w = np.ones(len(y)) if w is None else w
    W = w * p * (1 - p)
    I = X.T @ (X * W[:, None])
    sign, logdet = np.linalg.slogdet(I)
    ll = np.sum(w * (y * np.log(p) + (1 - y) * np.log(1 - p)))
    return ll + 0.5 * logdet, p, W, I


def firth_fit(X, y, free=None, beta0=None, off=None, maxit=200, tol=1e-9, w=None):
    """Maximise the Firth-penalised likelihood over the `free` coefficients.
    Coefficients not free stay at beta0 (used for profiling / LR tests).
    The penalty always uses the information matrix of the FULL design.
    w: optional case weights (as in R logistf weights=); None = unweighted (unchanged)."""
    X = np.asarray(X, float); y = np.asarray(y, float)
    n, k = X.shape
    off = np.zeros(n) if off is None else off
    beta = np.zeros(k) if beta0 is None else np.array(beta0, float)
    free = np.ones(k, bool) if free is None else np.asarray(free, bool)
    w = None if w is None else np.asarray(w, float)
    wv = np.ones(n) if w is None else w
    pl, p, W, I = _pen_ll(X, y, beta, off, w)
    for _ in range(maxit):
        Iinv = np.linalg.pinv(I)
        h = W * np.einsum('ij,jk,ik->i', X, Iinv, X)
        U = X.T @ (wv * (y - p) + h * (0.5 - p))
        Uf = U[free]
        step = np.zeros(k)
        step[free] = np.linalg.solve(I[np.ix_(free, free)], Uf)
        # cap and halve
        mx = np.max(np.abs(step))
        if mx > 5:
            step *= 5 / mx
        t = 1.0
        while True:
            nb = beta + t * step
            npl, np_, nW, nI = _pen_ll(X, y, nb, off, w)
            if npl >= pl - 1e-12 or t < 1e-6:
                break
            t /= 2
        beta, pl, p, W, I = nb, npl, np_, nW, nI
        if np.max(np.abs(t * step)) < tol:
            break
    cov = np.linalg.pinv(I)
    return dict(beta=beta, pl=pl, cov=cov, se=np.sqrt(np.diag(cov)))


def firth_lrt(X, y, cols, full=None):
    """Penalised LR test that the coefficients in `cols` are all 0."""
    full = full or firth_fit(X, y)
    k = X.shape[1]
    free = np.ones(k, bool); free[list(cols)] = False
    b0 = full['beta'].copy(); b0[list(cols)] = 0.0
    red = firth_fit(X, y, free=free, beta0=b0)
    stat = max(0.0, 2 * (full['pl'] - red['pl']))
    return stat, float(stats.chi2.sf(stat, len(cols)))


def firth_profile_ci(X, y, j, full=None, level=0.95, lincomb=None):
    """Profile penalised-likelihood CI for beta_j (or for c'beta via reparametrisation)."""
    X = np.asarray(X, float)
    if lincomb is not None:
        # reparametrise so that the target c'beta is a single coefficient:
        # choose j = index with c_j != 0; beta_j = (theta - sum_{i!=j} c_i beta_i)/c_j
        c = np.asarray(lincomb, float)
        j = int(np.flatnonzero(c)[0])
        T = np.eye(len(c)); T[j, :] = c          # theta = T beta
        X = X @ np.linalg.inv(T)
    full = firth_fit(X, y) if (full is None or lincomb is not None) else full
    bhat, pmax = full['beta'][j], full['pl']
    crit = stats.chi2.ppf(level, 1)
    k = X.shape[1]
    free = np.ones(k, bool); free[j] = False

    def f(b):
        b0 = full['beta'].copy(); b0[j] = b
        r = firth_fit(X, y, free=free, beta0=b0)
        return 2 * (pmax - r['pl']) - crit

    se = full['se'][j]
    out = []
    for sgn in (-1, 1):
        lo, step = bhat, max(se, 0.1)
        hi = bhat + sgn * step
        it = 0
        while f(hi) < 0 and it < 40:
            lo, hi = hi, hi + sgn * step
            step *= 1.6; it += 1
        if it >= 40:
            out.append(sgn * np.inf); continue
        out.append(optimize.brentq(f, min(lo, hi), max(lo, hi), xtol=1e-6))
    return bhat, out[0], out[1]


def firth_contrast(X, y, c, level=0.95):
    """Estimate, profile CI and PLR p-value for the linear contrast c'beta."""
    X = np.asarray(X, float); c = np.asarray(c, float)
    j = int(np.flatnonzero(c)[0])
    Tm = np.eye(len(c)); Tm[j, :] = c
    Xr = X @ np.linalg.inv(Tm)
    full = firth_fit(Xr, y)
    b, lo, hi = firth_profile_ci(Xr, y, j, full, level)
    _, p = firth_lrt(Xr, y, [j], full)
    return b, lo, hi, p


def design(df, terms):
    """Build an intercept + columns design from a dict name->Series."""
    cols = {'Intercept': np.ones(len(df))}
    cols.update({k: np.asarray(v, float) for k, v in terms.items()})
    return pd.DataFrame(cols, index=df.index)


def firth_table(X, y, names=None, profile=True):
    """Fit and return a tidy table of ORs with profile CIs and PLR p-values."""
    Xv = X.values if hasattr(X, 'values') else X
    names = names or list(X.columns)
    full = firth_fit(Xv, y)
    rows = []
    for j, nm in enumerate(names):
        if nm == 'Intercept':
            continue
        b, lo, hi = firth_profile_ci(Xv, y, j, full) if profile else \
            (full['beta'][j], full['beta'][j] - 1.96 * full['se'][j], full['beta'][j] + 1.96 * full['se'][j])
        _, p = firth_lrt(Xv, y, [j], full)
        rows.append(dict(term=nm, OR=np.exp(b), CI_low=np.exp(lo), CI_high=np.exp(hi),
                         logOR=b, SE=full['se'][j], p=p))
    return pd.DataFrame(rows), full


# ---------------------------------------------------------------- fast Cramer's V
class FastV:
    """Integer-code every feature once; compute bias-corrected V for any row subset."""
    def __init__(self, coded: pd.DataFrame, min_pair_n=30):
        self.cols = list(coded.columns)
        self.A = coded.values.astype(np.int64)     # -1 = missing
        self.K = [int(coded[c].max()) + 1 for c in self.cols]
        self.min_n = min_pair_n

    def v(self, rows, i, j):
        a = self.A[rows, i]; b = self.A[rows, j]
        m = (a >= 0) & (b >= 0)
        n = int(m.sum())
        if n < self.min_n:
            return np.nan, n
        ka, kb = self.K[i], self.K[j]
        t = np.bincount(a[m] * kb + b[m], minlength=ka * kb).reshape(ka, kb).astype(float)
        t = t[t.sum(1) > 0][:, t.sum(0) > 0]
        r, k = t.shape
        if r < 2 or k < 2:
            return np.nan, n
        e = np.outer(t.sum(1), t.sum(0)) / n
        chi2 = ((t - e) ** 2 / e).sum()
        phi2 = max(0.0, chi2 / n - (k - 1) * (r - 1) / (n - 1))
        rr = r - (r - 1) ** 2 / (n - 1); kk = k - (k - 1) ** 2 / (n - 1)
        den = min(rr - 1, kk - 1)
        return (float(np.sqrt(phi2 / den)) if den > 0 else np.nan), n

    def matrix(self, rows, feats):
        idx = [self.cols.index(f) for f in feats]
        V = np.full((len(idx), len(idx)), np.nan); N = np.zeros_like(V)
        for a in range(len(idx)):
            V[a, a] = 1.0
            for b in range(a + 1, len(idx)):
                v, n = self.v(rows, idx[a], idx[b])
                V[a, b] = V[b, a] = v; N[a, b] = N[b, a] = n
        return V, N


def code_features(df, feats, clean):
    out = {}
    for f in feats:
        v = clean(df[f])
        cats = sorted(v.dropna().unique())
        mp = {c: i for i, c in enumerate(cats)}
        out[f] = v.map(mp).fillna(-1).astype(int)
    return pd.DataFrame(out, index=df.index)


# ---------------------------------------------------------------- multiple imputation
def pmm_impute_age(sub, predictors, m=20, k_donors=5, seed=0):
    """Return m copies of sub['age'] with missing values imputed by PMM
    (Bayesian bootstrap of the OLS imputation model, 5 nearest donors)."""
    rng = np.random.default_rng(seed)
    Z = np.column_stack([np.ones(len(sub))] + [np.asarray(sub[p], float) for p in predictors])
    age = sub['age'].values.astype(float)
    obs = ~np.isnan(age)
    out = []
    for _ in range(m):
        bi = rng.choice(np.flatnonzero(obs), obs.sum(), replace=True)
        coef, *_ = np.linalg.lstsq(Z[bi], age[bi], rcond=None)
        coef_full, *_ = np.linalg.lstsq(Z[obs], age[obs], rcond=None)
        pred_mis = Z[~obs] @ coef
        pred_obs = Z[obs] @ coef_full
        a = age.copy()
        donors = age[obs]
        fill = []
        for pm in pred_mis:
            nn = np.argsort(np.abs(pred_obs - pm))[:k_donors]
            fill.append(donors[rng.choice(nn)])
        a[~obs] = fill
        out.append(a)
    return out


def rubin(ests, ses):
    ests, ses = np.asarray(ests), np.asarray(ses)
    m = len(ests)
    qbar = ests.mean(); ubar = (ses ** 2).mean(); b = ests.var(ddof=1)
    t = ubar + (1 + 1 / m) * b
    df = (m - 1) * (1 + ubar / ((1 + 1 / m) * b)) ** 2 if b > 0 else 1e6
    se = np.sqrt(t)
    p = 2 * stats.t.sf(abs(qbar / se), df)
    q = stats.t.ppf(0.975, df)
    return qbar, se, qbar - q * se, qbar + q * se, p
