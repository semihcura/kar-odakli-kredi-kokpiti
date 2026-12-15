import pandas as pd
from config import RAW_DIR, PROCESSED_DIR

RAW_FILE = RAW_DIR / "accepted_2007_to_2018Q4.csv.gz"
OUT_FILE = PROCESSED_DIR / "closed_loans.parquet"

# Kredi verildiği anda bilinen bilgiler (modelin girdisi olacak)
FEATURES = [
    "loan_amnt", "term", "int_rate", "installment", "grade", "sub_grade",
    "emp_length", "home_ownership", "annual_inc", "verification_status",
    "purpose", "addr_state", "dti", "delinq_2yrs", "earliest_cr_line",
    "fico_range_low", "fico_range_high", "inq_last_6mths", "open_acc",
    "pub_rec", "revol_bal", "revol_util", "total_acc", "mort_acc",
    "pub_rec_bankruptcies",
]

# Kredi verildikten SONRA oluşan bilgiler: modele girmez, sadece kârı hesaplamak için
OUTCOME_COLS = [
    "total_pymnt", "total_rec_prncp", "total_rec_int",
    "total_rec_late_fee", "recoveries", "collection_recovery_fee",
]

STATUS_MAP = {"Fully Paid": 0, "Charged Off": 1}


def load_closed_loans(force=False):
    """Kapanmış kredileri okur, kârı hesaplar, parquet olarak kaydeder."""
    if OUT_FILE.exists() and not force:
        return pd.read_parquet(OUT_FILE)

    wanted = set(FEATURES + OUTCOME_COLS + ["funded_amnt", "issue_d", "loan_status"])
    df = pd.read_csv(RAW_FILE, usecols=lambda c: c in wanted, low_memory=False)

    # Sonucu belli olmayan kredileri at
    df = df[df["loan_status"].isin(STATUS_MAP)].copy()
    df["default"] = df["loan_status"].map(STATUS_MAP)

    # Tarih ve vade
    df["issue_d"] = pd.to_datetime(df["issue_d"], format="%b-%Y")
    df["issue_year"] = df["issue_d"].dt.year
    df["term_months"] = df["term"].str.extract(r"(\d+)")[0].astype(int)

    # Gerçekleşmiş kâr ve getiri
    df["profit"] = df["total_pymnt"] - df["funded_amnt"]
    df["roi"] = df["profit"] / df["funded_amnt"]

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT_FILE, index=False)
    return df
