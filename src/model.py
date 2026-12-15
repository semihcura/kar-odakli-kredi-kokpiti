import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.isotonic import IsotonicRegression

from config import RANDOM_STATE

NUMERIC = [
    "loan_amnt", "int_rate", "installment", "annual_inc", "dti",
    "delinq_2yrs", "inq_last_6mths", "open_acc", "pub_rec", "revol_bal",
    "revol_util", "total_acc", "mort_acc", "pub_rec_bankruptcies",
]
CATEGORICAL = [
    "grade", "sub_grade", "home_ownership", "verification_status",
    "purpose", "addr_state",
]


def build_features(df):
    """Sadece kredi verildiği anda bilinen bilgilerden özellik tablosu üretir."""
    X = df[NUMERIC].copy()
    X["fico"] = (df["fico_range_low"] + df["fico_range_high"]) / 2

    emp = df["emp_length"].str.extract(r"(\d+)")[0].astype(float)
    emp[df["emp_length"] == "< 1 year"] = 0
    X["emp_years"] = emp

    first_year = pd.to_datetime(df["earliest_cr_line"], format="%b-%Y").dt.year
    X["credit_history_years"] = df["issue_year"] - first_year

    for c in CATEGORICAL:
        X[c] = df[c].astype("category")
    return X


def train_pd_model(X_train, y_train, X_valid, y_valid):
    """PD modelini eğitir, doğrulama kümesinde kalibre eder."""
    model = lgb.LGBMClassifier(
        n_estimators=300, learning_rate=0.05, num_leaves=31,
        min_child_samples=200, subsample=0.8, subsample_freq=1,
        colsample_bytree=0.8, random_state=RANDOM_STATE, verbose=-1,
    )
    model.fit(X_train, y_train)

    raw_valid = model.predict_proba(X_valid)[:, 1]
    calibrator = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1)
    calibrator.fit(raw_valid, y_valid)
    return model, calibrator


def predict_pd(model, calibrator, X):
    """Kalibre edilmiş temerrüt olasılığı."""
    raw = model.predict_proba(X)[:, 1]
    return calibrator.predict(raw)


def calibration_table(y_true, p, bins=10):
    """Tahmin edilen riske göre 10 gruba böler: tahmin ile gerçekleşen yan yana."""
    t = pd.DataFrame({"y": np.asarray(y_true), "p": np.asarray(p)})
    t["grup"] = pd.qcut(t["p"].rank(method="first"), bins, labels=False) + 1
    return t.groupby("grup").agg(
        kredi=("y", "size"), tahmin_pd=("p", "mean"), gerceklesen=("y", "mean")
    ).round(3)
