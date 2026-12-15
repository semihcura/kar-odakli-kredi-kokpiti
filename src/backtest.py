import numpy as np
import pandas as pd


def greedy_select(pool, score, budget):
    """Skora göre büyükten küçüğe sıralar, bütçe dolana kadar kredi alır."""
    amt = pool["funded_amnt"].to_numpy(float)
    order = np.argsort(-np.asarray(score))
    cum = np.cumsum(amt[order])
    mask = np.zeros(len(pool), dtype=bool)
    mask[order[cum <= budget]] = True
    return mask


def evaluate(pool, mask, name):
    """Seçilen portföyün GERÇEKLEŞEN sonuçlarını özetler."""
    sel = pool[mask]
    amt = sel["funded_amnt"]
    if len(sel) == 0:
        return {"strateji": name, "kredi": 0, "tutar_M": 0.0, "tahmini_pd": np.nan,
                "gerceklesen_batik": np.nan, "kar_M": 0.0, "getiri_%": np.nan}
    profit = float((amt * sel["real_roi"]).sum())
    return {
        "strateji": name,
        "kredi": int(mask.sum()),
        "tutar_M": amt.sum() / 1e6,
        "tahmini_pd": float(np.average(sel["pd_hat"], weights=amt)),
        "gerceklesen_batik": float(np.average(sel["default"], weights=amt)),
        "kar_M": profit / 1e6,
        "getiri_%": 100 * profit / amt.sum(),
    }


def random_baseline(pool, budget, n_rep=20, seed=42):
    """Rastgele seçimin ortalaması (n_rep tekrar)."""
    rng = np.random.default_rng(seed)
    rows = [evaluate(pool, greedy_select(pool, rng.random(len(pool)), budget), "x")
            for _ in range(n_rep)]
    avg = pd.DataFrame(rows).drop(columns="strateji").mean().to_dict()
    avg["strateji"] = "Rastgele seçim (20 tekrar ort.)"
    return avg
