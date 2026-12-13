# Who Buys Because of Advertising — and Who Would Buy Anyway?

> **Note:** This README was written with the help of AI (Claude by Anthropic).

Course project (Probability & Statistics, UC San Diego, Fall 2026).

We use a randomized SMS campaign run by the Russian grocery chain Lenta (687,029
customers, 75% texted / 25% held out) to ask three questions:

1. **Does the SMS work on average?** Difference in visit rates between the texted
   and held-out groups (the average treatment effect, ATE).
2. **Does it work better for some customers?** Effects by age, gender, number of
   children, store type and purchase frequency, with a test of equal effects
   (Cochran's Q), plus a logistic regression with treatment × feature
   interactions.
3. **Whom should we text on a limited budget?** We compare four targeting rules
   at equal budgets: random, highest predicted visit probability ("conversion"),
   a two-model uplift estimate (T-learner), and an interaction-model uplift estimate.

## Main results (full data)

| | Estimate | 95% CI |
|---|---|---|
| Visit rate, no SMS / SMS | 10.26% / 11.01% | |
| Average effect of the SMS | +0.75 pp (+7.4% relative) | [0.59, 0.92] pp |
| Heterogeneity by age / gender / children / store | p = 0.11 / 0.67 / 0.41 / 0.67 | |
| Heterogeneity by purchase frequency | p = 0.002 | |
| uplift@20%: random / conversion / two-model / interaction | 0.75 / 0.74 / 0.86 / 0.86 pp | (cross-fitted) |
| Two-model uplift minus random, at 20% | +0.11 pp | [−0.30, +0.51] pp |

In short, the SMS clearly works on average, but its effect is close to the
same for everyone. None of the targeting rules beats random targeting by a
statistically detectable margin. To detect the observed gain with 80% power we
would need about 29× more customers.

## Repository layout

```
run_all.py          full pipeline: data → balance → ATE → subgroups → models → evaluation
make_figures.py     redraw figures from results/ without refitting
src/
  config.py         paths, seeds, budgets, feature list
  data.py           download (SHA-256 checked), cleaning, train/test split
  stats.py          difference in means + Wald CI, subgroup effects, Cochran's Q, SMD
  models.py         conversion model, T-learner, interaction logit, cross-fitting
  evaluate.py       uplift@k, random baseline, paired bootstrap, decile calibration
  plots.py          report figures
results/            CSV tables + summary.json (every number in the report)
figures/            PDF/PNG figures
report/             NeurIPS-style LaTeX source of the report
```

## How to run

```bash
pip install -r requirements.txt
python run_all.py --sample 0.1   # 10% subsample, ~1 min: for development
python run_all.py                # full data, ~8 min on a laptop CPU
python make_figures.py           # optional: redraw figures only
cd report && latexmk -pdf main.tex
```

The data (~145 MB) downloads automatically on first run, from a GitHub mirror
with the scikit-uplift S3 bucket as fallback, and is checked against its
SHA-256 hash. The data folder is git-ignored.

## Methodological notes

* **Randomization check.** All 190 purchase-history and demographic features
  are balanced between groups (|SMD| < 0.03). The exceptions are
  `response_sms` (SMD 0.20) and `response_viber` (0.07), the customer's past
  response rate to messages. These appear to depend on group membership, so
  they are excluded from all models.
* **Evaluation.** Each targeting rule ranks customers using a model that never
  saw them. Inside the top-k%, SMS and no-SMS customers are still randomized,
  so the difference in their visit rates is an unbiased estimate of the effect
  on the targeted group. The main results use 5-fold cross-fitting, so all
  687k customers serve as evaluation data. The single 70/30 split from the
  project plan is also reported.
* **Uncertainty.** Wald CIs for differences in proportions. Paired Poisson
  bootstrap (1,000 resamples) for differences between strategies. 1,000
  random draws for the random-targeting band.

## Data source

Lenta uplift dataset, BigTarget hackathon (Lenta × Microsoft, 2020),
distributed through [scikit-uplift](https://www.uplift-modeling.com/en/latest/api/datasets/fetch_lenta.html).
