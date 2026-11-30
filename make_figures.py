"""Re-draw all figures from saved results (no model fitting needed).

    python make_figures.py
"""
import json

import pandas as pd

from src import config as C
from src import plots

R = json.load(open(C.RESULTS_DIR / "summary.json"))
subs = {by: pd.read_csv(C.RESULTS_DIR / f"subgroup_{by}.csv", dtype={by: str})
        for by in ["age_group", "gender", "children_grp", "store", "freq"]}
plots.forest(subs, C.FIG_DIR / "fig_subgroups", R["ate"]["ate"], R["heterogeneity"])

cur = pd.read_csv(C.RESULTS_DIR / "uplift_curves_crossfit.csv")
curves = {n: g.reset_index(drop=True) for n, g in cur.groupby("strategy")}
rnd = pd.read_csv(C.RESULTS_DIR / "random_policy_crossfit.csv")
plots.uplift_curves(curves, rnd, R["ate"]["ate"], C.FIG_DIR / "fig_uplift_curves")

dec = pd.read_csv(C.RESULTS_DIR / "deciles_crossfit.csv")
plots.deciles({n: g for n, g in dec.groupby("strategy")}, C.FIG_DIR / "fig_deciles")

plots.interaction_coefs(pd.read_csv(C.RESULTS_DIR / "interaction_coefs.csv"),
                        C.FIG_DIR / "fig_interactions")
print("figures written to", C.FIG_DIR)
