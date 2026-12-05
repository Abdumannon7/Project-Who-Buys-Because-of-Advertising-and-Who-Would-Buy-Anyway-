import numpy as np
import pandas as pd

from .stats import Z, diff_in_means


def top_k_mask(score, k, rng=None, groups=None):
    if groups is not None:
        score, groups = np.asarray(score), np.asarray(groups)
        mask = np.zeros(len(score), bool)
        for g in np.unique(groups):
            idx = np.flatnonzero(groups == g)
            mask[idx] = top_k_mask(score[idx], k, rng)
        return mask
    n = len(score)
    m = int(round(k * n))
    # tiny random jitter breaks ties deterministically
    rng = rng or np.random.default_rng(0)
    s = np.asarray(score) + rng.uniform(0, 1e-12, n)
    idx = np.argpartition(-s, m - 1)[:m]
    mask = np.zeros(n, bool)
    mask[idx] = True
    return mask


def uplift_at_k(y, t, score, k, groups=None):
    mask = top_k_mask(score, k, groups=groups)
    r = diff_in_means(np.asarray(y)[mask], np.asarray(t)[mask])
    r["k"] = k
    r["n_targeted"] = int(mask.sum())
    # Expected extra visits per 1,000 customers in the whole base:
    r["extra_visits_per_1000"] = 1000 * k * r["ate"]
    return r


def uplift_curve(y, t, score, ks, groups=None):
    return pd.DataFrame([uplift_at_k(y, t, score, k, groups) for k in ks])


def random_policy(y, t, k, n_draws, seed):
    """Distribution of uplift@k under random targeting."""
    rng = np.random.default_rng(seed)
    y, t = np.asarray(y), np.asarray(t)
    n, m = len(y), int(round(k * len(y)))
    vals = np.empty(n_draws)
    for b in range(n_draws):
        idx = rng.choice(n, m, replace=False)
        vals[b] = diff_in_means(y[idx], t[idx])["ate"]
    return vals


def paired_bootstrap_diff(y, t, score_a, score_b, k, n_boot, seed,
                          groups=None):
    rng = np.random.default_rng(seed)
    y = np.asarray(y, float)
    t = np.asarray(t).astype(bool)
    ma = top_k_mask(score_a, k, groups=groups)
    mb = (np.ones(len(y), bool) if score_b is None
          else top_k_mask(score_b, k, groups=groups))

    def wdiff(w, m):
        w1, w0 = w * (m & t), w * (m & ~t)
        return (w1 @ y) / w1.sum() - (w0 @ y) / w0.sum()

    obs = wdiff(np.ones_like(y), ma) - wdiff(np.ones_like(y), mb)
    boots = np.empty(n_boot)
    for b in range(n_boot):
        w = rng.poisson(1.0, len(y)).astype(float)
        boots[b] = wdiff(w, ma) - wdiff(w, mb)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return dict(diff=obs, lo=lo, hi=hi,
                p_value=float(2 * min((boots <= 0).mean(), (boots >= 0).mean())))


def decile_calibration(y, t, score, n_bins=10, groups=None):
    """Predicted vs. observed uplift by score decile (1 = highest score)."""
    d = pd.DataFrame(dict(y=np.asarray(y), t=np.asarray(t),
                          s=np.asarray(score),
                          g=0 if groups is None else np.asarray(groups)))
    d["bin"] = n_bins - d.groupby("g")["s"].transform(
        lambda s: pd.qcut(s.rank(method="first"), n_bins, labels=False))
    rows = []
    for b, g in d.groupby("bin"):
        r = diff_in_means(g["y"], g["t"])
        rows.append(dict(decile=int(b), predicted=g["s"].mean(),
                         observed=r["ate"], lo=r["lo"], hi=r["hi"],
                         base_rate=g.loc[g.t == 0, "y"].mean()))
    return pd.DataFrame(rows)
