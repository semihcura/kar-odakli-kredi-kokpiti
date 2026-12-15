import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import streamlit as st

from config import PROCESSED_DIR
from src.profit import funding_cost
from src.optimizer import select_portfolio
from src.backtest import evaluate, greedy_select, random_baseline

st.set_page_config(page_title="Kâr Odaklı Kredi Karar Kokpiti", layout="wide")

DATA_FILE = PROCESSED_DIR / "app_pool.parquet"


@st.cache_data
def load_pool():
    return pd.read_parquet(DATA_FILE)


def prepare(raw, funding_rate, stress):
    """Senaryoya göre PD, beklenen getiri ve gerçekleşen getiriyi hesaplar."""
    p = raw.copy()
    p["pd_raw"] = raw["pd_hat"]
    p["pd_hat"] = (raw["pd_hat"] * stress).clip(0, 1)
    cost = funding_cost(funding_rate)
    p["exp_roi"] = (1 - p["pd_hat"]) * p["r_paid"] + p["pd_hat"] * p["r_def"] - cost
    p["real_roi"] = p["net_roi"] - cost
    return p


@st.cache_data(show_spinner="Optimizasyon çalışıyor...")
def solve(raw, budget_share, funding_rate, stress, grade_cap, state_cap, pd_cap):
    p = prepare(raw, funding_rate, stress)
    budget = budget_share * p["funded_amnt"].sum()
    mask, status = select_portfolio(
        p, budget, max_grade_share=grade_cap, max_state_share=state_cap,
        max_avg_pd=pd_cap, time_limit=60,
    )
    fallback = False
    if status != "Optimal":
        # Yedek plan: solver başarısız olursa en düşük PD'li kredileri bütçe dolana kadar al
        mask = greedy_select(p, -p["pd_hat"].to_numpy(), budget)
        fallback = True
    return mask, status, fallback


@st.cache_data(show_spinner="Risk-getiri eğrisi hesaplanıyor...")
def frontier(raw, budget_share, funding_rate, stress, grade_cap, state_cap):
    p = prepare(raw, funding_rate, stress)
    budget = budget_share * p["funded_amnt"].sum()
    base = float(np.average(p["pd_hat"], weights=p["funded_amnt"]))
    rows = []
    for m in [0.5, 0.65, 0.8, 1.0, 1.25, 1.6]:
        cap = base * m
        mask, _ = select_portfolio(
            p, budget, max_grade_share=grade_cap, max_state_share=state_cap,
            max_avg_pd=cap, time_limit=30,
        )
        sel = p[mask]
        if len(sel) == 0:
            continue
        amt = sel["funded_amnt"]
        rows.append({
            "Ort. PD sınırı (%)": round(cap * 100, 1),
            "Beklenen getiri (%)": 100 * float((amt * sel["exp_roi"]).sum() / amt.sum()),
            "Gerçekleşen getiri (%)": 100 * float((amt * sel["real_roi"]).sum() / amt.sum()),
            "Kredi sayısı": len(sel),
            "Kullanılan bütçe (%)": 100 * float(amt.sum() / budget),
        })
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ veri
if not DATA_FILE.exists():
    st.error(f"Veri dosyası bulunamadı: {DATA_FILE}. Önce notebook'ta app_pool.parquet dosyasını üretin.")
    st.stop()

raw = load_pool()
base_avg_pd = float(np.average(raw["pd_hat"], weights=raw["funded_amnt"]))
default_pd_cap = float(np.clip(round(base_avg_pd * 100 * 2) / 2, 3.0, 25.0))

# ------------------------------------------------------------------ yan panel
with st.sidebar.form("params"):
    st.header("Senaryo parametreleri")
    budget_share = st.slider("Bütçe (havuzun yüzdesi)", 10, 60, 30, step=5) / 100
    funding_rate = st.slider("Fonlama maliyeti (yıllık %)", 0.0, 6.0, 2.0, step=0.5) / 100
    stress = st.slider("PD stres çarpanı", 0.8, 1.5, 1.0, step=0.05)
    grade_cap = st.slider("Tek bir notun azami payı (%)", 20, 60, 40, step=5) / 100
    state_cap = st.slider("Tek bir eyaletin azami payı (%)", 10, 40, 20, step=5) / 100
    pd_cap_on = st.checkbox("Portföy ortalama PD sınırı uygula", value=True)
    pd_cap_val = st.slider("Ortalama PD sınırı (%, stres sonrası)", 3.0, 25.0, default_pd_cap, step=0.5) / 100
    st.form_submit_button("Optimizasyonu çalıştır")

pd_cap = pd_cap_val if pd_cap_on else None

# ------------------------------------------------------------------ hesap
p = prepare(raw, funding_rate, stress)
budget = budget_share * p["funded_amnt"].sum()
mask, status, fallback = solve(raw, budget_share, funding_rate, stress, grade_cap, state_cap, pd_cap)
sel = p[mask]
n_sel = int(mask.sum())

# ------------------------------------------------------------------ başlık
st.title("Kâr Odaklı Kredi Karar Kokpiti")
st.caption(
    "LendingClub 2015 başvuru havuzu (10.000 gerçek kredi, 36 aylık). Model 2010-2014 verisiyle eğitildi; "
    "'gerçekleşen' sonuçlar 2015 kredilerinin gerçek ödeme akışlarıdır (backtest)."
)

# ------------------------------------------------------------------ KPI
if n_sel == 0:
    st.warning(
        "Bu senaryoda hiçbir kredinin beklenen getirisi fonlama maliyetini ve kısıtları karşılamıyor; "
        "portföy boş. Fonlama maliyetini düşürmeyi veya kısıtları gevşetmeyi deneyin."
    )
else:
    amt = sel["funded_amnt"]
    exp_profit = float((amt * sel["exp_roi"]).sum())
    real_profit = float((amt * sel["real_roi"]).sum())
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Seçilen kredi", f"{n_sel:,}")
    k2.metric("Kullanılan tutar", f"{amt.sum() / 1e6:.1f} M$", f"bütçenin %{100 * amt.sum() / budget:.0f}'i", delta_color="off")
    k3.metric("Beklenen kâr", f"{exp_profit / 1e6:.2f} M$", f"%{100 * exp_profit / amt.sum():.2f} getiri", delta_color="off")
    k4.metric("Gerçekleşen kâr", f"{real_profit / 1e6:.2f} M$", f"%{100 * real_profit / amt.sum():.2f} getiri", delta_color="off")
    k5.metric("Gerçekleşen batık oranı", f"%{100 * np.average(sel['default'], weights=amt):.1f}",
              f"tahmin %{100 * np.average(sel['pd_hat'], weights=amt):.1f}", delta_color="off")

# ------------------------------------------------------------------ guardrails
with st.expander("Güvenlik kontrolleri (guardrails)", expanded=True):
    if fallback:
        st.warning(f"Optimizasyon çözücüsü başarısız oldu (durum: {status}). Yedek kural devrede: en düşük PD'li krediler seçildi.")
    else:
        st.success(f"Optimizasyon durumu: {status}")

    pool_pred = float(np.average(p["pd_raw"], weights=p["funded_amnt"]))
    pool_real = float(np.average(p["default"], weights=p["funded_amnt"]))
    if pool_real > 1.10 * pool_pred:
        st.warning(
            f"Model kayması: Havuzda tahmin edilen batık oranı %{100 * pool_pred:.1f}, gerçekleşen %{100 * pool_real:.1f}. "
            "Model riski olduğundan düşük tahmin ediyor (kredi kalitesi eğitim dönemine göre kötüleşmiş). "
            "PD stres çarpanını artırarak ihtiyatlı bir senaryo deneyin."
        )
    else:
        st.success(f"Kalibrasyon makul: tahmin %{100 * pool_pred:.1f}, gerçekleşen %{100 * pool_real:.1f}.")

    if n_sel > 0:
        gap = 100 * (exp_profit - real_profit) / amt.sum()
        if gap > 1.5:
            st.warning(f"İyimserlik uyarısı: beklenen getiri gerçekleşenden {gap:.1f} puan yüksek.")
        if n_sel < 200:
            st.warning("Portföy 200 krediden küçük; sonuçlar istatistiksel olarak güvenilir değil.")
        g_share = sel.groupby("grade")["funded_amnt"].sum() / amt.sum()
        s_share = sel.groupby("addr_state")["funded_amnt"].sum() / amt.sum()
        st.info(
            f"Yoğunlaşma: en büyük not payı %{100 * g_share.max():.0f} (sınır %{100 * grade_cap:.0f}), "
            f"en büyük eyalet payı %{100 * s_share.max():.0f} (sınır %{100 * state_cap:.0f}), "
            f"ortalama PD %{100 * np.average(sel['pd_hat'], weights=amt):.1f}"
            + (f" (sınır %{100 * pd_cap:.1f})." if pd_cap is not None else " (sınır yok).")
        )

# ------------------------------------------------------------------ strateji karşılaştırması
st.subheader("Stratejilerin karşılaştırması (aynı bütçe, gerçekleşen sonuçlar)")
rows = [
    random_baseline(p, budget),
    evaluate(p, greedy_select(p, p["int_rate"].to_numpy(), budget), "Yüksek faiz önce"),
    evaluate(p, greedy_select(p, -p["int_rate"].to_numpy(), budget), "Düşük faiz önce (LC notu)"),
    evaluate(p, greedy_select(p, -p["pd_hat"].to_numpy(), budget), "Düşük risk önce (PD modeli)"),
    evaluate(p, greedy_select(p, p["exp_roi"].to_numpy(), budget), "Model getiri (kısıtsız)"),
    evaluate(p, mask, "MILP (kısıtlı optimizasyon)"),
]
comp = pd.DataFrame(rows).set_index("strateji")
comp.columns = ["Kredi", "Tutar (M$)", "Tahmini PD", "Gerçekleşen batık", "Kâr (M$)", "Getiri (%)"]
col_a, col_b = st.columns([3, 2])
col_a.dataframe(comp.round(3))
col_b.bar_chart(comp["Getiri (%)"])

# ------------------------------------------------------------------ portföy bileşimi
if n_sel > 0:
    st.subheader("Portföy bileşimi (not bazında tutar payı)")
    comp_grade = pd.DataFrame({
        "Havuz": p.groupby("grade")["funded_amnt"].sum() / p["funded_amnt"].sum(),
        "Seçilen portföy": sel.groupby("grade")["funded_amnt"].sum() / amt.sum(),
    }).fillna(0)
    st.bar_chart(comp_grade)

# ------------------------------------------------------------------ risk-getiri eğrisi
st.subheader("Risk iştahı ve getiri")
if st.checkbox("Risk-getiri eğrisini hesapla (yaklaşık 10-30 sn)"):
    fr = frontier(raw, budget_share, funding_rate, stress, grade_cap, state_cap)
    if len(fr) > 0:
        st.line_chart(fr.set_index("Ort. PD sınırı (%)")[["Beklenen getiri (%)", "Gerçekleşen getiri (%)"]])
        st.dataframe(fr.round(2))
        st.caption("Ortalama PD sınırı gevşedikçe beklenen getiri artar; gerçekleşen getirinin aynı hızda artmaması model iyimserliğinin işaretidir.")

# ------------------------------------------------------------------ varsayımlar
with st.expander("Varsayımlar ve sınırlamalar"):
    st.markdown(
        "- Getiriler 3 yıllık toplam net getiridir (yıllıklandırılmamıştır). Fonlama maliyeti = yıllık oran x 3 yıl x ortalama kalan anapara oranı.\n"
        "- Havuzda yalnızca LendingClub'ın onayladığı krediler var; reddedilen başvuruların sonucu bilinmiyor (seçilim yanlılığı).\n"
        "- Maliyet, bütçe ve yoğunlaşma limitleri örnek senaryo girdileridir, gerçek bir bankanın politikası değildir.\n"
        "- PD stres çarpanı yalnızca karar anındaki tahmini değiştirir; gerçekleşen sonuçlar değişmez.\n"
        "- Bu bir karar destek ve simülasyon aracıdır, canlı bir kredi onay sistemi değildir."
    )
