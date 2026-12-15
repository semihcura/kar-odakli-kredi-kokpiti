import numpy as np
import pulp


def select_portfolio(pool, budget, max_grade_share=0.40, max_state_share=0.20,
                     max_avg_pd=None, top_states=5, time_limit=120):
    """Beklenen kârı maksimize eden kredi alt kümesini seçer (MILP).

    pool: funded_amnt, grade, addr_state, pd_hat, exp_roi sütunlu tablo.
    Dönüş: (boolean maske, solver durumu)
    """
    amt = pool["funded_amnt"].to_numpy(float)
    exp_profit = amt * pool["exp_roi"].to_numpy(float)
    pdh = pool["pd_hat"].to_numpy(float)
    n = len(pool)

    prob = pulp.LpProblem("kredi_secimi", pulp.LpMaximize)
    x = [pulp.LpVariable(f"x{i}", cat="Binary") for i in range(n)]

    def expr(coefs):
        return pulp.LpAffineExpression([(x[i], float(c)) for i, c in enumerate(coefs) if c != 0])

    # Amaç: beklenen toplam kâr
    prob += expr(exp_profit)

    # 1) Bütçe
    prob += expr(amt) <= float(budget)

    # 2) Not (grade) yoğunlaşma sınırı: her notun payı <= max_grade_share
    grades = pool["grade"].to_numpy()
    for g in np.unique(grades):
        coef = amt * ((grades == g).astype(float) - max_grade_share)
        prob += expr(coef) <= 0

    # 3) Eyalet yoğunlaşma sınırı (havuzdaki en büyük eyaletler için)
    states = pool["addr_state"].astype(str).to_numpy()
    biggest = pool["addr_state"].astype(str).value_counts().index[:top_states]
    for s in biggest:
        coef = amt * ((states == s).astype(float) - max_state_share)
        prob += expr(coef) <= 0

    # 4) Portföy ortalama PD sınırı (tutar ağırlıklı)
    if max_avg_pd is not None:
        prob += expr(amt * (pdh - max_avg_pd)) <= 0

    solver = pulp.PULP_CBC_CMD(msg=False, timeLimit=time_limit, gapRel=0.001)
    prob.solve(solver)

    mask = np.array([(v.value() or 0) > 0.5 for v in x])
    return mask, pulp.LpStatus[prob.status]
