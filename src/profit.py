import lightgbm as lgb

from config import RANDOM_STATE

# 36 aylık eşit taksitli kredide ortalama kalan anapara oranı: (n+1)/(2n)
AVG_BALANCE_RATIO = (36 + 1) / (2 * 36)
TERM_YEARS = 3


def funding_cost(funding_rate):
    """Fonlama maliyetinin kredi tutarına oranı (yıllık faiz x 3 yıl x ortalama bakiye)."""
    return funding_rate * TERM_YEARS * AVG_BALANCE_RATIO


def _regressor():
    return lgb.LGBMRegressor(
        n_estimators=200, learning_rate=0.05, num_leaves=15,
        min_child_samples=300, subsample=0.8, subsample_freq=1,
        colsample_bytree=0.8, random_state=RANDOM_STATE, verbose=-1,
    )


def train_outcome_models(X_train, roi_train, default_train):
    """İki model: ödenen kredilerin getirisi ve batan kredilerin getirisi (LGD'yi içerir)."""
    paid = (default_train == 0).to_numpy()
    m_paid = _regressor().fit(X_train[paid], roi_train[paid])
    m_def = _regressor().fit(X_train[~paid], roi_train[~paid])
    return m_paid, m_def


def expected_roi(m_paid, m_def, X, pd_hat, funding_rate=0.02):
    """Beklenen net getiri = (1-PD)*getiri_ödenirse + PD*getiri_batarsa - fonlama maliyeti."""
    gross = (1 - pd_hat) * m_paid.predict(X) + pd_hat * m_def.predict(X)
    return gross - funding_cost(funding_rate)
