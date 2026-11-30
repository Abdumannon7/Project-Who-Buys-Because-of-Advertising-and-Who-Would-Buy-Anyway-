"""Project-wide constants."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
FIG_DIR = ROOT / "figures"

# Lenta uplift dataset (BigTarget hackathon, Lenta x Microsoft, 2020).
# Primary mirror: GitHub release used by the `libuplift` package.
# Fallback: the scikit-uplift S3 bucket.
DATA_URLS = [
    "https://github.com/jszymon/uplift_sklearn_data/releases/download/Lenta/lenta_dataset.csv.gz",
    "https://sklift.s3.eu-west-2.amazonaws.com/lenta_dataset.csv.gz",
]
DATA_FILE = "lenta_dataset.csv.gz"
DATA_SHA256 = "9002bc5c52ab64c2d68f517cb339075687a380d7b407eef1926bd9eda5f31e5d"

SEED = 42
TEST_SIZE = 0.30
BUDGETS = [0.05, 0.10, 0.20, 0.30, 0.50]   # fractions of customers we may text
MAIN_BUDGET = 0.20
N_BOOT = 1000
N_RANDOM_DRAWS = 1000

AGE_BINS = [18, 30, 40, 50, 60, 91]
AGE_LABELS = ["18-29", "30-39", "40-49", "50-59", "60+"]

# Curated, interpretable pre-campaign features used by the logistic models.
FEATURES = [
    "age10",            # (age - 45) / 10
    "female",
    "gender_unknown",
    "children",         # capped at 3
    "main_format",      # 1 = grocery store, 0 = superstore
    "tenure_years",     # months_from_register / 12
    # response_sms / response_viber are deliberately EXCLUDED: they are the
    # only covariates imbalanced between groups (SMD 0.20 / 0.07 vs < 0.03 for
    # all 190 others), so they appear to depend on group membership (e.g. a
    # persistent holdout that received fewer past messages) and are not valid
    # pre-treatment covariates for effect estimation.
    "log_cheques_12m",  # log(1 + receipts in last 12 months, summed over groups)
    "log_spend_12m",    # log(1 + spend in last 12 months, summed over groups)
    "food_share_15d",
    "promo_share_15d",
    "mean_discount_depth_15d",
    "profile_missing",  # loyalty-profile fields absent
]
