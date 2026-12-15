import argparse

from config import ROOT, PROCESSED_DIR
from src.data_loader import load_closed_loans
from src.features import add_net_profit, select_mature_loans, time_split
from src.model import build_features, train_pd_model
from src.profit import train_outcome_models
from src.app_data import build_app_pool
from src.walkforward import run_walkforward
from src.sensitivity import run_sensitivity
from src.report import build_readme

RESULTS = ROOT / "results"


def main(force=False):
    RESULTS.mkdir(exist_ok=True)

    print("1/5 Veri yükleniyor...", flush=True)
    df = load_closed_loans()
    d36 = select_mature_loans(add_net_profit(df))
    train, valid, test = time_split(d36)

    print("2/5 PD ve getiri modelleri eğitiliyor...", flush=True)
    X = build_features(d36)
    y = d36["default"]
    Xtr, ytr = X.loc[train.index], y.loc[train.index]
    Xva, yva = X.loc[valid.index], y.loc[valid.index]
    model, cal = train_pd_model(Xtr, ytr, Xva, yva)
    m_paid, m_def = train_outcome_models(Xtr, train["net_roi"], ytr)

    print("3/5 Kokpit verisi hazırlanıyor...", flush=True)
    app_pool = build_app_pool(test, X, model, cal, m_paid, m_def)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    app_pool.to_parquet(PROCESSED_DIR / "app_pool.parquet", index=False)

    wf_path = RESULTS / "walkforward_results.csv"
    if force or not wf_path.exists():
        print("4/5 Walk-forward backtest (uzun sürer)...", flush=True)
        run_walkforward(d36, X).to_csv(wf_path, index=False)
    else:
        print("4/5 Walk-forward sonucu mevcut, atlandı (yeniden için --force).", flush=True)

    print("5/5 Duyarlılık analizi ve README...", flush=True)
    sens = run_sensitivity(app_pool)
    sens.to_csv(RESULTS / "sensitivity.csv", index=False)
    build_readme(wf_path, RESULTS / "sensitivity.csv", ROOT / "README.md")
    print("Bitti.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true", help="walk-forward'u yeniden hesapla")
    main(force=parser.parse_args().force)
