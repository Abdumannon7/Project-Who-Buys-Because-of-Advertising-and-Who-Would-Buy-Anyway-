"""Download, verify, clean and split the Lenta uplift dataset."""
import hashlib
import urllib.request

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from . import config as C


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(force=False):
    """Download the raw CSV (~145 MB) and check its SHA-256."""
    C.DATA_DIR.mkdir(exist_ok=True)
    path = C.DATA_DIR / C.DATA_FILE
    if path.exists() and not force and _sha256(path) == C.DATA_SHA256:
        return path
    last_err = None
    for url in C.DATA_URLS:
        try:
            print(f"Downloading {url}")
            urllib.request.urlretrieve(url, path)
            if _sha256(path) == C.DATA_SHA256:
                return path
            last_err = RuntimeError("checksum mismatch")
        except Exception as e:  # noqa: BLE001
            last_err = e
    raise RuntimeError(f"Could not download the Lenta dataset: {last_err}")


def load_raw():
    cache = C.DATA_DIR / "lenta.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    df = pd.read_csv(download())
    try:
        df.to_parquet(cache)
    except ImportError:
        pass
    return df


def clean(df):
    """Build treatment/outcome columns and the curated feature set."""
    out = pd.DataFrame(index=df.index)
    out["T"] = (df["group"] == "test").astype(int)
    out["Y"] = df["response_att"].astype(int)

    # Demographics. Ages outside [18, 90] are treated as data-entry errors.
    age = df["age"].where(df["age"].between(18, 90))
    out["age"] = age
    out["age_group"] = pd.cut(age, C.AGE_BINS, right=False, labels=C.AGE_LABELS)
    g = df["gender"].fillna("Unknown").replace({"Unspecified": "Unknown"})
    out["gender"] = g
    out["female"] = (g == "F").astype(int)
    out["gender_unknown"] = (g == "Unknown").astype(int)
    out["children_raw"] = df["children"]
    out["profile_missing"] = df["children"].isna().astype(int)

    # Purchase behaviour (all measured before the campaign).
    cheq = df.filter(regex=r"^cheque_count_12m_g\d+$").sum(axis=1)
    spend = df.filter(regex=r"^sale_sum_12m_g\d+$").sum(axis=1)
    out["log_cheques_12m"] = np.log1p(cheq)
    out["log_spend_12m"] = np.log1p(spend.clip(lower=0))

    out["children"] = df["children"].clip(upper=3)
    out["main_format"] = df["main_format"]
    out["tenure_years"] = df["months_from_register"] / 12
    for c in ["response_sms", "response_viber", "food_share_15d",
              "promo_share_15d", "mean_discount_depth_15d"]:
        out[c] = df[c]
    out["age10"] = (out["age"] - 45) / 10

    # Median-impute numeric features (medians are label-free, so no leakage
    # of the outcome; the profile_missing / gender_unknown flags keep the info).
    for c in C.FEATURES:
        if out[c].isna().any():
            out[c] = out[c].fillna(out[c].median())
    return out


def split(df, sample_frac=None, seed=C.SEED):
    """Stratified train/test split on (treatment, outcome)."""
    if sample_frac:
        df = df.sample(frac=sample_frac, random_state=seed)
    strata = df["T"].astype(str) + df["Y"].astype(str)
    tr, te = train_test_split(df, test_size=C.TEST_SIZE,
                              stratify=strata, random_state=seed)
    return tr.copy(), te.copy()
