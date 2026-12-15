from src.model import predict_pd


def build_app_pool(test, X, model, cal, m_paid, m_def, pool_size=10000, seed=42):
    """Kokpitin kullanacağı hazır tablo: tahminler + gerçekleşen sonuçlar."""
    pool = test.sample(pool_size, random_state=seed)
    Xp = X.loc[pool.index]

    out = pool[["funded_amnt", "grade", "addr_state", "int_rate",
                "default", "net_roi", "issue_year"]].copy()
    out["pd_hat"] = predict_pd(model, cal, Xp)
    out["r_paid"] = m_paid.predict(Xp)   # ödenirse beklenen getiri
    out["r_def"] = m_def.predict(Xp)     # batarsa beklenen getiri
    return out.reset_index(drop=True)
