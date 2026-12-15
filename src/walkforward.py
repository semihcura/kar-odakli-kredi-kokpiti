import numpy as np
import pandas as pd

from src.model import train_pd_model, predict_pd
from src.profit import train_outcome_models, expected_roi, funding_cost
from src.optimizer import select_portfolio
from src.backtest import evaluate, greedy_select, random_baseline

FIRST_TRAIN_YEAR = 2010

STRATEGY_ORDER = [
    "Rastgele seçim (20 tekrar ort.)",
    "Yüksek faiz önce",
    "Düşük faiz önce (LC notu)",
    "Düşük risk önce (PD modeli)",
    "Model getiri (kısıtsız)",
    "MILP (kısıtlı)",
]


def run_one_year(d36, X, test_year, funding_rate=0.02, pool_size=20000,
                 budget_share=0.30, n_pools=5, seed=42):
    """Walk-forward: test yılından önceki yıllarla eğit, bir önceki yılla kalibre et, test yılında ölç."""
    tr = d36[d36["issue_year"].between(FIRST_TRAIN_YEAR, test_year - 2)]
    va = d36[d36["issue_year"] == test_year - 1]
    te = d36[d36["issue_year"] == test_year]

    model, cal = train_pd_model(X.loc[tr.index], tr["default"], X.loc[va.index], va["default"])
    m_paid, m_def = train_outcome_models(X.loc[tr.index], tr["net_roi"], tr["default"])

    rows = []
    for k in range(n_pools):
        pool = te.sample(min(pool_size, len(te)), random_state=seed + k).copy()
        Xp = X.loc[pool.index]
        pool["pd_hat"] = predict_pd(model, cal, Xp)
        pool["exp_roi"] = expected_roi(m_paid, m_def, Xp, pool["pd_hat"].to_numpy(), funding_rate)
        pool["real_roi"] = pool["net_roi"] - funding_cost(funding_rate)

        budget = budget_share * pool["funded_amnt"].sum()
        avg_pd = np.average(pool["pd_hat"], weights=pool["funded_amnt"])
        mask, _ = select_portfolio(pool, budget, max_avg_pd=avg_pd)

        res = [
            random_baseline(pool, budget),
            evaluate(pool, greedy_select(pool, pool["int_rate"].to_numpy(), budget), "Yüksek faiz önce"),
            evaluate(pool, greedy_select(pool, -pool["int_rate"].to_numpy(), budget), "Düşük faiz önce (LC notu)"),
            evaluate(pool, greedy_select(pool, -pool["pd_hat"].to_numpy(), budget), "Düşük risk önce (PD modeli)"),
            evaluate(pool, greedy_select(pool, pool["exp_roi"].to_numpy(), budget), "Model getiri (kısıtsız)"),
            evaluate(pool, mask, "MILP (kısıtlı)"),
        ]
        for r in res:
            r["havuz"] = k
            r["test_yili"] = test_year
        rows.extend(res)
    return pd.DataFrame(rows)


def run_walkforward(d36, X, test_years=(2013, 2014, 2015), **kwargs):
    parts = []
    for yr in test_years:
        print(f"{yr} test yılı çalışıyor...", flush=True)
        parts.append(run_one_year(d36, X, yr, **kwargs))
    return pd.concat(parts, ignore_index=True)


def summarize(res):
    """Strateji x yıl: ortalama getiri (%) ve havuzlar arası standart sapma."""
    mean = res.pivot_table(index="strateji", columns="test_yili", values="getiri_%", aggfunc="mean")
    std = res.pivot_table(index="strateji", columns="test_yili", values="getiri_%", aggfunc="std")
    return mean.reindex(STRATEGY_ORDER).round(2), std.reindex(STRATEGY_ORDER).round(2)
