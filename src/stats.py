"""Basic causal estimators for a randomized experiment."""
import numpy as np
import pandas as pd
from scipy import stats

Z = stats.norm.ppf(0.975)


def diff_in_means(y, t, w=None):
    """ATE estimate (difference in proportions) with Wald 95% CI.

    Valid because treatment was randomized: E[Y|T=1]-E[Y|T=0] = E[Y(1)-Y(0)].
    """
    y = np.asarray(y, float)
    t = np.asarray(t).astype(bool)
    y1, y0 = y[t], y[~t]
    n1, n0 = len(y1), len(y0)
    p1, p0 = y1.mean(), y0.mean()
    se = np.sqrt(p1 * (1 - p1) / n1 + p0 * (1 - p0) / n0)
    est = p1 - p0
    return dict(n=n1 + n0, n_treated=n1, n_control=n0, p_treated=p1,
                p_control=p0, ate=est, se=se, lo=est - Z * se,
                hi=est + Z * se, z=est / se,
                p_value=2 * (1 - stats.norm.cdf(abs(est / se))))


def subgroup_effects(df, by):
    rows = []
    for level, g in df.groupby(by, observed=True):
        r = diff_in_means(g["Y"], g["T"])
        r[by] = level
        rows.append(r)
    return pd.DataFrame(rows)


def cochran_q(sub):
    """Test H0: the treatment effect is the same in every subgroup.

    Q = sum_g w_g (tau_g - tau_bar)^2, w_g = 1/SE_g^2, ~ chi2(G-1) under H0.
    """
    w = 1 / sub["se"] ** 2
    tau_bar = np.sum(w * sub["ate"]) / np.sum(w)
    q = float(np.sum(w * (sub["ate"] - tau_bar) ** 2))
    dof = len(sub) - 1
    return dict(Q=q, dof=dof, p_value=float(1 - stats.chi2.cdf(q, dof)),
                pooled=float(tau_bar))


def smd(x, t):
    """Standardized mean difference between treated and control."""
    x = np.asarray(x, float)
    t = np.asarray(t).astype(bool)
    a, b = x[t], x[~t]
    s = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)
    return (a.mean() - b.mean()) / s if s > 0 else 0.0
