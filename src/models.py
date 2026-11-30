"""Scoring models for the four targeting strategies."""
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import config as C


def _logreg():
    return make_pipeline(StandardScaler(),
                         LogisticRegression(max_iter=2000, C=1.0))


class ConversionModel:
    """P(visit | x) without the SMS: fitted on control customers only.

    Ranking by this score = 'target the customers who are already most
    likely to visit' (common industry practice).
    """

    def fit(self, df):
        ctrl = df[df["T"] == 0]
        self.m = _logreg().fit(ctrl[C.FEATURES], ctrl["Y"])
        return self

    def score(self, df):
        return self.m.predict_proba(df[C.FEATURES])[:, 1]


class TLearner:
    """Two separate classifiers: mu1(x) on treated, mu0(x) on control.

    tau_hat(x) = mu1(x) - mu0(x).
    """

    def __init__(self, base="logit", features=None):
        self.base = base
        self.features = features or C.FEATURES

    def _make(self):
        if self.base == "logit":
            return _logreg()
        return HistGradientBoostingClassifier(
            max_iter=300, learning_rate=0.05, max_leaf_nodes=31,
            min_samples_leaf=200, l2_regularization=1.0,
            random_state=C.SEED)

    def fit(self, df):
        X = df[self.features]
        t = df["T"] == 1
        self.m1 = self._make().fit(X[t], df.loc[t, "Y"])
        self.m0 = self._make().fit(X[~t], df.loc[~t, "Y"])
        return self

    def predict_mu(self, df):
        X = df[self.features]
        return self.m1.predict_proba(X)[:, 1], self.m0.predict_proba(X)[:, 1]

    def score(self, df):
        p1, p0 = self.predict_mu(df)
        return p1 - p0


class InteractionModel:
    """One logistic regression with treatment x feature interactions.

    logit P(Y=1) = b0 + b'x + g*T + d'(T*x).
    The d coefficients show how the SMS effect (on the log-odds scale)
    changes with each feature. tau_hat(x) = P(Y|x,T=1) - P(Y|x,T=0).
    """

    def __init__(self, features=None):
        self.features = features or C.FEATURES

    def fit(self, df):
        d = df[["Y", "T"] + self.features].copy()
        # Standardize continuous features so coefficients are comparable;
        # keep binary indicators as 0/1.
        self.mu, self.sd = {}, {}
        for c in self.features:
            if d[c].nunique() > 2:
                self.mu[c], self.sd[c] = d[c].mean(), d[c].std()
                d[c] = (d[c] - self.mu[c]) / self.sd[c]
        rhs = " + ".join(self.features)
        self.formula = f"Y ~ T * ({rhs})"
        self.res = smf.logit(self.formula, data=d).fit(disp=0, maxiter=200)
        return self

    def _prep(self, df):
        d = df[self.features].copy()
        for c in self.mu:
            d[c] = (d[c] - self.mu[c]) / self.sd[c]
        return d

    def score(self, df):
        d = self._prep(df)
        p1 = self.res.predict(d.assign(T=1))
        p0 = self.res.predict(d.assign(T=0))
        return np.asarray(p1 - p0)

    def interaction_table(self):
        p = self.res.params
        ci = self.res.conf_int()
        rows = []
        for name in p.index:
            if name.startswith("T:") or name == "T":
                rows.append(dict(term=name, coef=p[name], lo=ci.loc[name, 0],
                                 hi=ci.loc[name, 1],
                                 p_value=self.res.pvalues[name]))
        return pd.DataFrame(rows)


def crossfit_scores(df, n_folds=5, seed=C.SEED, include_gbm=True):
    """Out-of-fold scores for every customer (K-fold cross-fitting).

    Each customer is scored by models fitted on the other K-1 folds, so the
    whole dataset can be used for evaluation without ever scoring a customer
    with a model that saw them.
    """
    from sklearn.model_selection import StratifiedKFold
    strata = df["T"].astype(str) + df["Y"].astype(str)
    skf = StratifiedKFold(n_folds, shuffle=True, random_state=seed)
    fold = np.zeros(len(df), int)
    names = ["Conversion", "Two-model uplift", "Interaction uplift"]
    if include_gbm:
        names.append("GBM two-model (robustness)")
    out = {n: np.zeros(len(df)) for n in names}
    for f, (itr, ite) in enumerate(skf.split(df, strata)):
        tr, te = df.iloc[itr], df.iloc[ite]
        fold[ite] = f
        out["Conversion"][ite] = ConversionModel().fit(tr).score(te)
        out["Two-model uplift"][ite] = TLearner("logit").fit(tr).score(te)
        out["Interaction uplift"][ite] = InteractionModel().fit(tr).score(te)
        if include_gbm:
            out["GBM two-model (robustness)"][ite] = \
                TLearner("gbm").fit(tr).score(te)
    return out, fold
