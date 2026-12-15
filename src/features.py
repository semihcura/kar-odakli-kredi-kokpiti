import pandas as pd

TRAIN_YEARS = (2010, 2013)
VALID_YEAR = 2014
TEST_YEAR = 2015


def add_net_profit(df):
    """Tahsilat komisyonunu da düşerek net kâr ve getiriyi hesaplar."""
    df = df.copy()
    df["net_profit"] = (
        df["total_pymnt"] - df["collection_recovery_fee"] - df["funded_amnt"]
    )
    df["net_roi"] = df["net_profit"] / df["funded_amnt"]
    return df


def select_mature_loans(df):
    """Sadece 36 aylık krediler: vadesi 2018 sonuna kadar dolmuş olanlar."""
    return df[df["term_months"] == 36].copy()


def time_split(df):
    """Zamana göre eğitim / doğrulama / test bölmesi."""
    train = df[df["issue_year"].between(*TRAIN_YEARS)].copy()
    valid = df[df["issue_year"] == VALID_YEAR].copy()
    test = df[df["issue_year"] == TEST_YEAR].copy()
    return train, valid, test
