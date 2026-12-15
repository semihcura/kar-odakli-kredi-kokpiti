import pandas as pd

from src.walkforward import summarize

RANDOM = "Rastgele seçim (20 tekrar ort.)"
LC = "Düşük faiz önce (LC notu)"
PDR = "Düşük risk önce (PD modeli)"
MILP = "MILP (kısıtlı)"


def md_table(df, index_name="", fmt="{:.2f}"):
    cols = [str(c) for c in df.columns]
    lines = ["| " + index_name + " | " + " | ".join(cols) + " |",
             "|---|" + "---:|" * len(cols)]
    for idx, row in df.iterrows():
        vals = ["" if pd.isna(v) else fmt.format(v) for v in row]
        lines.append(f"| {idx} | " + " | ".join(vals) + " |")
    return "\n".join(lines)


TEMPLATE = """# Kâr Odaklı Kredi Karar Kokpiti

Bir kredi havuzunda **hangi kredileri, hangi bütçe ve risk limitleri altında vermeliyim ki beklenen kâr en yüksek olsun?** sorusunu yanıtlayan uçtan uca bir karar destek projesi. Temerrüt tahmini (PD) ile getiri modellerini, yoğunlaşma ve risk kısıtlı bir **MILP portföy optimizasyonuna** bağlar; sonuçları geçmiş verideki **gerçekleşen ödeme akışlarıyla** ölçer ve etkileşimli bir Streamlit kokpitinde sunar.

![Kokpit](docs/kokpit.png)

## Problem

Çoğu kredi modeli "kim temerrüde düşer?" sorusunda (AUC) durur. Bir banka ise para ve risk bütçesiyle karar verir: hangi başvurulara ne kadar kredi açılırsa gerçekleşen kâr en yüksek olur? Bu proje modeli doğrudan bu karara bağlar ve kararı, sonuçları önceden bilinen geçmiş krediler üzerinde backtest eder.

## Veri

- **LendingClub kabul edilmiş krediler, 2007-2018** (Kaggle, `accepted_2007_to_2018Q4`). Veri boyutu ve lisans nedeniyle repoda yoktur.
- 1,35 milyon kapanmış kredi (Fully Paid / Charged Off); analizde, vadesi veri tarihine kadar dolmuş **36 aylık yaklaşık 1,02 milyon kredi** kullanıldı. Vadesi veri tarihinde henüz dolmamış 60 aylık kredilerin yalnızca erken kapananları görüleceği için (sansür yanlılığı) 60 aylıklar dışarıda bırakıldı.
- Sentetik veri yoktur; kâr, gerçek ödeme akışlarından hesaplanır: `net kâr = toplam ödeme - tahsilat komisyonu - verilen kredi`.

## Yaklaşım

1. **Veri ve sızıntı kontrolü:** Model yalnızca kredi verildiği anda bilinen değişkenleri görür. Kredi sonrası oluşan sütunlar (ödemeler, tahsilatlar) sadece kâr hesabında kullanılır.
2. **Zaman bazlı bölme:** Eğitim 2010-2013, kalibrasyon 2014, test 2015. Walk-forward backtestte her test yılı kendisinden önceki yıllarla eğitilir.
3. **PD modeli:** LightGBM + isotonic kalibrasyon.
4. **Beklenen getiri:** `(1 - PD) x getiri_ödenirse + PD x getiri_batarsa - fonlama maliyeti` (iki ayrı getiri regresyonu).
5. **MILP optimizasyonu (PuLP/CBC):** Beklenen kârı maksimize eder. Kısıtlar: bütçe, tek bir notun payı, en büyük 5 eyaletin payı, portföy ortalama PD sınırı.
6. **Kokpit (Streamlit):** Senaryo parametreleri, strateji karşılaştırması, risk-getiri eğrisi ve guardrail uyarıları (model kayması, iyimserlik, yoğunlaşma, çözücü başarısızsa yedek kural).

## Sonuçlar

### Walk-forward backtest

Aynı bütçeyle, her test yılı için 5 farklı 20.000 kredilik başvuru havuzu. Değerler **gerçekleşen** 3 yıllık net getiri (%), fonlama maliyeti %2 varsayımıyla.

[[WF_TABLE]]

[[BULLETS]]

### Duyarlılık analizi (2015 havuzu, geriye dönük senaryo)

PD stres çarpanı ve fonlama maliyeti değiştikçe **gerçekleşen** getiri (%). Ortalama PD sınırı her satırda stres sonrası havuz ortalamasına eşitlenmiştir.

[[SENS_TABLE]]

> Bu tablo geriye dönük bir senaryo analizidir: 2015'in zor bir yıl olduğu sonradan biliniyor. Stres çarpanı bir model sonucu değil, kayma bekleyen bir bankanın ihtiyatlı senaryosudur; başarı metriği olarak sunulmamalıdır.

## Sınırlamalar

- Yalnızca LendingClub'ın zaten onayladığı krediler gözlemlenir; reddedilen başvuruların sonucu bilinmez (seçilim yanlılığı, reject inference yapılmadı).
- Getiriler 3 yıllık toplamdır, yıllıklandırılmamıştır. Fonlama maliyeti basit bir yaklaşımdır (yıllık oran x 3 x ortalama kalan anapara oranı).
- Bütçe, yoğunlaşma limitleri ve fonlama maliyeti örnek senaryo girdileridir; gerçek bir bankanın politikası değildir.
- Optimizasyon, modelin en iyimser hatalı olduğu kredileri seçme eğilimindedir ("optimizer'ın laneti"): beklenen kâr, gerçekleşen kârın üzerindedir. Performans her yerde **gerçekleşen** sonuçlarla raporlanır.
- Veri ABD pazarına aittir (2007-2018); Türkiye'ye taşınabilirlik yöntem düzeyindedir. Bu bir karar destek ve simülasyon aracıdır, canlı bir kredi onay sistemi değildir.

## Proje yapısı

```
app/streamlit_app.py     # kokpit
src/data_loader.py       # veri okuma, kâr hesabı
src/features.py          # net kâr, 36 aylık filtre, zaman bölmesi
src/model.py             # PD modeli + kalibrasyon
src/profit.py            # beklenen getiri modelleri, fonlama maliyeti
src/optimizer.py         # MILP portföy seçimi
src/backtest.py          # strateji kıyasları
src/walkforward.py       # walk-forward backtest
src/sensitivity.py       # duyarlılık analizi
src/report.py            # bu README'nin tablolarını üretir
run_pipeline.py          # uçtan uca çalıştırma
results/                 # backtest ve duyarlılık sonuçları (CSV)
```

## Çalıştırma

```bash
conda create -n bankacilik python=3.10 -y
conda activate bankacilik
pip install -r requirements.txt

# Kaggle'dan accepted_2007_to_2018Q4.csv.gz dosyasını data/raw/ klasörüne koyun
python run_pipeline.py        # modeller, results/ ve kokpit verisi (walk-forward için --force)
streamlit run app/streamlit_app.py
```

Not: `run_pipeline.py` bu README'yi yeniden üretir. Metni değiştirmek için `src/report.py` içindeki şablonu düzenleyin.
"""


KONSTR = "Model getiri (kısıtsız)"
HIGHRATE = "Yüksek faiz önce"


def make_bullets(mean, std):
    """Yorum maddelerini sonuç tablosundan üretir; sabit iddia içermez."""
    diff = lambda a, b: mean.loc[a] - mean.loc[b]
    d_rand, d_lc, d_pd = (diff(MILP, x).mean() for x in (RANDOM, LC, PDR))
    pd_diff = diff(MILP, PDR)
    noise = float(std.loc[[MILP, PDR]].max().max())
    same_sign = bool((pd_diff > 0).all() or (pd_diff < 0).all())
    clear = same_sign and float(pd_diff.abs().min()) > 2 * noise

    lines = [
        f"- MILP'nin ortalama getiri farkı (pozitif = MILP önde): rastgele seçime göre **{d_rand:+.2f} puan**, "
        f"LendingClub'ın kendi faiz notuna dayalı seçime göre **{d_lc:+.2f} puan**, "
        f"PD'ye dayalı basit eşik stratejisine göre **{d_pd:+.2f} puan**.",
    ]
    if clear:
        lines.append(
            f"- PD eşik stratejisine karşı yıllık fark {pd_diff.min():+.2f} ile {pd_diff.max():+.2f} puan arasında ve "
            f"havuz gürültüsünün (standart sapma en çok {noise:.1f} puan) belirgin biçimde üzerinde."
        )
    else:
        lines.append(
            f"- PD eşik stratejisine karşı yıllık fark {pd_diff.min():+.2f} ile {pd_diff.max():+.2f} puan arasında; "
            f"havuzlar arası standart sapma en çok {noise:.1f} puan olduğundan bu fark istatistiksel olarak belirsizdir, "
            "kesin üstünlük iddia edilmemelidir."
        )
    hi = mean.loc[HIGHRATE]
    lines.append(
        f"- Yüksek faizli kredileri öncelemenin getirisi yıllara göre {hi.min():.2f} ile {hi.max():.2f} arasında değişti."
    )
    cons = diff(MILP, KONSTR)
    lines.append(
        f"- Kısıtların etkisi: MILP ile kısıtsız model arasındaki getiri farkı yıllara göre {cons.min():+.2f} ile "
        f"{cons.max():+.2f} puan (negatif = kısıtların getiri maliyeti)."
    )
    per_year = ", ".join(f"{yr}: {v:+.2f}" for yr, v in diff(MILP, RANDOM).items())
    lines.append(f"- MILP'nin rastgele seçime göre yıllık farkı (puan): {per_year}.")
    return "\n".join(lines)


def build_readme(wf_csv, sens_csv, out_path):
    wf = pd.read_csv(wf_csv)
    mean, std = summarize(wf)
    mean.columns = [f"{c}" for c in mean.columns]

    sens = pd.read_csv(sens_csv)
    order = sens["strateji"].drop_duplicates().tolist()
    piv = sens.pivot_table(index="strateji", columns="fonlama_%", values="getiri_%", aggfunc="mean")
    piv = piv.reindex(order)
    piv.columns = [f"Fonlama %{c:g}" for c in piv.columns]

    text = (TEMPLATE
            .replace("[[WF_TABLE]]", md_table(mean, "Strateji / test yılı"))
            .replace("[[BULLETS]]", make_bullets(mean, std))
            .replace("[[SENS_TABLE]]", md_table(piv, "Strateji")))
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(text)
    return out_path
