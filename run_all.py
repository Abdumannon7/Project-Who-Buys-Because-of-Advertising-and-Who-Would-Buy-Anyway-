"""Run the full analysis end to end.

    python run_all.py                 # full dataset (687k customers, ~5 min)
    python run_all.py --sample 0.1    # 10% development subsample

Outputs: results/*.csv, results/summary.json, figures/*.pdf|png
"""
import argparse
import json
import time

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats as st

from src import config as C
from src import plots
from src.data import clean, load_raw, split
from src.evaluate import (decile_calibration, paired_bootstrap_diff,
                          random_policy, top_k_mask, uplift_curve)
from src.models import (ConversionModel, InteractionModel, TLearner,
                        crossfit_scores)
from src.stats import Z, cochran_q, diff_in_means, smd, subgroup_effects


def jsonable(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def balance_table(df):
    vars_ = ["age", "female", "children_raw", "main_format", "tenure_years",
             "log_cheques_12m", "log_spend_12m", "food_share_15d",
             "promo_share_15d", "response_sms", "response_viber"]
    rows = []
    for v in vars_:
        ok = df[v].notna()
        x, t = df.loc[ok, v], df.loc[ok, "T"]
        rows.append(dict(variable=v, mean_treated=x[t == 1].mean(),
                         mean_control=x[t == 0].mean(), smd=smd(x, t)))
    return pd.DataFrame(rows)


def all_feature_smd(raw):
    t = (raw["group"] == "test").to_numpy()
    out = []
    for c in raw.columns:
        if c == "response_att" or not pd.api.types.is_numeric_dtype(raw[c]):
            continue
        a, b = raw.loc[t, c].dropna(), raw.loc[~t, c].dropna()
        s = np.sqrt((a.var() + b.var()) / 2)
        if s > 0:
            out.append(dict(variable=c, smd=(a.mean() - b.mean()) / s))
    return pd.DataFrame(out).sort_values("smd", key=np.abs, ascending=False)


def evaluate_policies(y, t, scores, groups, tag, R):
    """uplift@k curves, random baseline, paired bootstrap, deciles."""
    ks = np.round(np.arange(0.05, 1.0001, 0.05), 2)
    curves = {}
    for name, s in scores.items():
        c = uplift_curve(y, t, s, ks, groups)
        c["strategy"] = name
        curves[name] = c
    rnd = {k: random_policy(y, t, k, C.N_RANDOM_DRAWS, C.SEED) for k in ks}
    rnd_df = pd.DataFrame(dict(
        k=ks, mean=[rnd[k].mean() for k in ks],
        lo=[np.percentile(rnd[k], 2.5) for k in ks],
        hi=[np.percentile(rnd[k], 97.5) for k in ks]))
    pd.concat(curves.values()).to_csv(C.RESULTS_DIR / f"uplift_curves_{tag}.csv", index=False)
    rnd_df.to_csv(C.RESULTS_DIR / f"random_policy_{tag}.csv", index=False)

    tab = []
    for k in C.BUDGETS:
        row = dict(k=k, Random=float(rnd_df.loc[np.isclose(rnd_df.k, k), "mean"].iloc[0]))
        for name, c in curves.items():
            r = c[np.isclose(c.k, k)].iloc[0]
            row[name], row[name + "_lo"], row[name + "_hi"] = r["ate"], r["lo"], r["hi"]
            row[name + "_base"] = r["p_control"]
            row[name + "_n"] = r["n_targeted"]
        tab.append(row)
    tab = pd.DataFrame(tab)
    tab.to_csv(C.RESULTS_DIR / f"uplift_at_k_{tag}.csv", index=False)

    comps = {}
    pairs = [("Two-model uplift", "Conversion"),
             ("Interaction uplift", "Conversion"),
             ("Two-model uplift", "Interaction uplift"),
             ("Two-model uplift", None), ("Interaction uplift", None),
             ("Conversion", None), ("GBM two-model (robustness)", None)]
    for a, b in pairs:
        if a not in scores or (b is not None and b not in scores):
            continue
        comps[f"{a} vs {b or 'Random'}"] = paired_bootstrap_diff(
            y, t, scores[a], None if b is None else scores[b],
            C.MAIN_BUDGET, C.N_BOOT, C.SEED, groups=groups)
    R[f"comparisons_{tag}"] = comps
    R[f"uplift_at_k_{tag}"] = tab.to_dict(orient="records")
    print(f"--- evaluation: {tag}")
    print(tab[["k", "Random"] + list(scores)].round(4).to_string())
    for k_, v in comps.items():
        print(f"  {k_}: {100*v['diff']:+.3f} pp [{100*v['lo']:+.3f}, "
              f"{100*v['hi']:+.3f}] p={v['p_value']:.3f}")

    cal = {}
    for name in ["Conversion", "Two-model uplift", "Interaction uplift"]:
        d = decile_calibration(y, t, scores[name], groups=groups)
        d["strategy"] = name
        cal[name] = d
    pd.concat(cal.values()).to_csv(C.RESULTS_DIR / f"deciles_{tag}.csv", index=False)
    return curves, rnd_df, cal


def main(sample=None):
    t0 = time.time()
    C.RESULTS_DIR.mkdir(exist_ok=True)
    C.FIG_DIR.mkdir(exist_ok=True)
    R = {}

    # ---------------------------------------------------------------- data
    raw = load_raw()
    if sample:
        raw = raw.sample(frac=sample, random_state=C.SEED)
    df = clean(raw)
    R.update(n_customers=len(df), treated_share=df["T"].mean(),
             visit_rate=df["Y"].mean(), n_raw_features=raw.shape[1] - 2,
             age_invalid=int((raw["age"].notna() & ~raw["age"].between(18, 90)).sum()),
             age_missing=int(raw["age"].isna().sum()),
             profile_missing=int(df["profile_missing"].sum()))
    print(f"[data] {len(df):,} customers; treated {R['treated_share']:.3f}")

    # ------------------------------------------------- randomization check
    bal = balance_table(df)
    bal.to_csv(C.RESULTS_DIR / "balance.csv", index=False)
    allsmd = all_feature_smd(raw)
    allsmd.to_csv(C.RESULTS_DIR / "balance_all_features.csv", index=False)
    R["n_features_checked"] = len(allsmd)
    R["n_features_smd_gt_0.1"] = int((allsmd.smd.abs() > 0.1).sum())
    R["n_features_smd_gt_0.05"] = int((allsmd.smd.abs() > 0.05).sum())
    R["max_abs_smd_excl_response"] = float(
        allsmd[~allsmd.variable.str.startswith("response_")].smd.abs().max())
    print(bal.round(4).to_string())

    # ------------------------------------------------------ overall effect
    ate = diff_in_means(df["Y"], df["T"])
    ate["relative_lift"] = ate["ate"] / ate["p_control"]
    R["ate"] = ate
    print(f"[ate] {100*ate['ate']:.3f} pp [{100*ate['lo']:.3f}, {100*ate['hi']:.3f}], "
          f"z={ate['z']:.2f}, relative lift {100*ate['relative_lift']:.1f}%")

    # ---------------------------------------------------- subgroup effects
    df["children_grp"] = df["children_raw"].clip(upper=3).map(
        {0: "0", 1: "1", 2: "2", 3: "3+"})
    df["store"] = df["main_format"].map({1: "Grocery", 0: "Superstore"})
    df["freq"] = pd.qcut(df["log_cheques_12m"].rank(method="first"), 3,
                         labels=["Low", "Medium", "High"])
    subs, hetero = {}, {}
    for by in ["age_group", "gender", "children_grp", "store", "freq"]:
        s = subgroup_effects(df.dropna(subset=[by]), by)
        if by == "gender":
            s = s[s["gender"] != "Unknown"].reset_index(drop=True)
        s["relative_lift"] = s["ate"] / s["p_control"]
        subs[by], hetero[by] = s, cochran_q(s)
        s.to_csv(C.RESULTS_DIR / f"subgroup_{by}.csv", index=False)
        print(f"[subgroup {by}] Q={hetero[by]['Q']:.2f} df={hetero[by]['dof']} "
              f"p={hetero[by]['p_value']:.4f}")
        print(s[[by, "n", "p_control", "p_treated", "ate", "lo", "hi",
                 "relative_lift"]].round(4).to_string())
    R["heterogeneity"] = hetero
    R["subgroups"] = {k: v.to_dict(orient="records") for k, v in subs.items()}
    plots.forest(subs, C.FIG_DIR / "fig_subgroups", ate["ate"], hetero)

    # ------------------- interaction model on all data (coefficient inference)
    im_full = InteractionModel().fit(df)
    it = im_full.interaction_table()
    m = int((it.term != "T").sum())
    it["p_bonferroni"] = np.where(it.term == "T", it.p_value,
                                  np.minimum(it.p_value * m, 1.0))
    it.to_csv(C.RESULTS_DIR / "interaction_coefs.csv", index=False)
    R["interaction_n_terms"] = m
    R["interaction_T_coef"] = it[it.term == "T"].iloc[0].to_dict()
    R["interaction_n_sig_raw"] = int(((it.term != "T") & (it.p_value < .05)).sum())
    R["interaction_n_sig_bonf"] = int(((it.term != "T") & (it.p_bonferroni < .05)).sum())
    # likelihood-ratio test of H0: all treatment-feature interactions are 0
    d = df[["Y", "T"] + C.FEATURES].copy()
    for c in im_full.mu:
        d[c] = (d[c] - im_full.mu[c]) / im_full.sd[c]
    restricted = smf.logit("Y ~ T + " + " + ".join(C.FEATURES), data=d).fit(disp=0)
    lr = 2 * (im_full.res.llf - restricted.llf)
    R["lr_test_interactions"] = dict(LR=lr, dof=m, p_value=float(1 - st.chi2.cdf(lr, m)))
    print(it.round(4).to_string())
    print("[LR test]", R["lr_test_interactions"])
    plots.interaction_coefs(it, C.FIG_DIR / "fig_interactions")

    # ------------------------- evaluation A: single 70/30 split (as planned)
    tr, te = split(df)
    R["n_train"], R["n_test"] = len(tr), len(te)
    models = {"Conversion": ConversionModel(), "Two-model uplift": TLearner("logit"),
              "Interaction uplift": InteractionModel(),
              "GBM two-model (robustness)": TLearner("gbm")}
    scores_split = {n: mdl.fit(tr).score(te) for n, mdl in models.items()}
    evaluate_policies(te["Y"].to_numpy(), te["T"].to_numpy(), scores_split,
                      None, "split", R)

    # ---------------------- evaluation B: 5-fold cross-fitting (main result)
    scores_cf, fold = crossfit_scores(df, n_folds=5)
    y, t = df["Y"].to_numpy(), df["T"].to_numpy()
    curves, rnd_df, cal = evaluate_policies(y, t, scores_cf, fold, "crossfit", R)
    plots.uplift_curves(curves, rnd_df, ate["ate"], C.FIG_DIR / "fig_uplift_curves")
    plots.deciles(cal, C.FIG_DIR / "fig_deciles")
    R["score_corr_spearman"] = pd.DataFrame(scores_cf).corr("spearman").round(3).to_dict()

    # who does each strategy target at the main budget?
    prof = []
    for name in ["Conversion", "Two-model uplift", "Interaction uplift", None]:
        mk = (np.ones(len(df), bool) if name is None
              else top_k_mask(scores_cf[name], C.MAIN_BUDGET, groups=fold))
        g = df[mk]
        prof.append(dict(strategy=name or "All customers", age=g["age"].mean(),
                         female=g["female"].mean(), children=g["children_raw"].mean(),
                         log_cheques_12m=g["log_cheques_12m"].mean(),
                         base_rate=g.loc[g["T"] == 0, "Y"].mean()))
    prof = pd.DataFrame(prof)
    prof.to_csv(C.RESULTS_DIR / "targeted_profile.csv", index=False)
    R["targeted_profile"] = prof.to_dict(orient="records")
    print(prof.round(3).to_string())

    # "sure things": top conversion decile vs. deciles 2-4
    top = top_k_mask(scores_cf["Conversion"], 0.10, groups=fold)
    d24 = top_k_mask(scores_cf["Conversion"], 0.40, groups=fold) & ~top
    a, b = diff_in_means(y[top], t[top]), diff_in_means(y[d24], t[d24])
    dlt = a["ate"] - b["ate"]
    se = np.sqrt(a["se"] ** 2 + b["se"] ** 2)
    R["sure_things_test"] = dict(
        top_decile=a["ate"], top_decile_lo=a["lo"], top_decile_hi=a["hi"],
        top_decile_base=a["p_control"], dec2_4=b["ate"], dec2_4_lo=b["lo"],
        dec2_4_hi=b["hi"], dec2_4_base=b["p_control"], diff=dlt,
        lo=dlt - Z * se, hi=dlt + Z * se,
        p_value=float(2 * (1 - st.norm.cdf(abs(dlt / se)))))
    print("[sure things]", {k: round(v, 4) for k, v in R["sure_things_test"].items()})

    # ------------------------------------------------- power / detectability
    cmp = R["comparisons_crossfit"]["Two-model uplift vs Random"]
    gain = cmp["diff"]
    boot_se = (cmp["hi"] - cmp["lo"]) / (2 * Z)
    n = len(df)
    # SE scales as 1/sqrt(n): n needed for 80% power at alpha = 0.05
    n_needed = n * ((Z + st.norm.ppf(0.8)) * boot_se / gain) ** 2 if gain > 0 else float("inf")
    R["power"] = dict(observed_gain_vs_random=gain, bootstrap_se_gain=boot_se,
                      mde_80pct=(Z + st.norm.ppf(0.8)) * boot_se,
                      n_needed_80pct_power=n_needed, n_needed_multiple=n_needed / n)
    print("[power]", {k: round(float(v), 5) for k, v in R["power"].items()})

    R["runtime_sec"] = time.time() - t0
    name = "summary.json" if not sample else f"summary_sample{sample}.json"
    with open(C.RESULTS_DIR / name, "w") as f:
        json.dump(R, f, indent=2, default=jsonable)
    print(f"[done] {R['runtime_sec']:.0f}s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", type=float, default=None,
                    help="fraction of customers to use (development mode)")
    main(ap.parse_args().sample)
