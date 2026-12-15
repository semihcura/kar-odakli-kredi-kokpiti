import numpy as np
import pandas as pd

from src.profit import funding_cost
from src.optimizer import select_portfolio
from src.backtest import evaluate, greedy_select, random_baseline


def _prepare(raw, funding_rate, stress):
    p = raw.copy()
    p["pd_hat"] = (raw["pd_hat"] * stress).clip(0, 1)
    cost = funding_cost(funding_rate)
    p["exp_roi"] = (1 - p["pd_hat"]) * p["r_paid"] + p["pd_hat"] * p["r_def"] - cost
    p["real_roi"] = p["net_roi"] - cost
    return p


def run_sensitivity(raw, stresses=(1.0, 1.15, 1.3, 1.5), fundings=(0.0, 0.02, 0.04),
                    budget_share=0.30, grade_cap=0.40, state_cap=0.20):
    """Stres x fonlama maliyeti duyarlılığı (geriye dönük senaryo analizi).

    Ortalama PD sınırı her senaryoda stres sonrası havuz ortalama PD'sine eşitlenir;
    böylece stresin etkisi, sınırın sıkılaşmasıyla karışmaz.
    """
    rows = []
    for f in fundings:
        base = _prepare(raw, f, 1.0)
        budget = budget_share * base["funded_amnt"].sum()
        refs = [
            random_baseline(base, budget),
            evaluate(base, greedy_select(base, -base["int_rate"].to_numpy(), budget),
                     "Düşük faiz önce (LC notu)"),
            evaluate(base, greedy_select(base, -base["pd_hat"].to_numpy(), budget),
                     "Düşük risk önce (PD modeli)"),
        ]
        for r in refs:
            r["fonlama_%"] = 100 * f
            r["stres"] = np.nan
            rows.append(r)
        for s in stresses:
            p = _prepare(raw, f, s)
            cap = float(np.average(p["pd_hat"], weights=p["funded_amnt"]))
            mask, status = select_portfolio(
                p, budget, max_grade_share=grade_cap, max_state_share=state_cap,
                max_avg_pd=cap, time_limit=60,
            )
            r = evaluate(p, mask, f"MILP (stres {s:g})")
            r["fonlama_%"] = 100 * f
            r["stres"] = s
            r["durum"] = status
            rows.append(r)
    return pd.DataFrame(rows)
