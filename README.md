# Kâr Odaklı Kredi Karar Kokpiti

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

| Strateji / test yılı | 2013 | 2014 | 2015 |
|---|---:|---:|---:|
| Rastgele seçim (20 tekrar ort.) | 7.75 | 5.73 | 3.28 |
| Yüksek faiz önce | 8.92 | 5.83 | 1.99 |
| Düşük faiz önce (LC notu) | 5.74 | 4.60 | 3.78 |
| Düşük risk önce (PD modeli) | 7.19 | 5.95 | 4.34 |
| Model getiri (kısıtsız) | 9.81 | 7.52 | 4.60 |
| MILP (kısıtlı) | 9.81 | 7.50 | 4.72 |

- MILP'nin ortalama getiri farkı (pozitif = MILP önde): rastgele seçime göre **+1.76 puan**, LendingClub'ın kendi faiz notuna dayalı seçime göre **+2.64 puan**, PD'ye dayalı basit eşik stratejisine göre **+1.52 puan**.
- PD eşik stratejisine karşı yıllık fark +0.38 ile +2.62 puan arasında; havuzlar arası standart sapma en çok 0.6 puan olduğundan bu fark istatistiksel olarak belirsizdir, kesin üstünlük iddia edilmemelidir.
- Yüksek faizli kredileri öncelemenin getirisi yıllara göre 1.99 ile 8.92 arasında değişti.
- Kısıtların etkisi: MILP ile kısıtsız model arasındaki getiri farkı yıllara göre -0.02 ile +0.12 puan (negatif = kısıtların getiri maliyeti).
- MILP'nin rastgele seçime göre yıllık farkı (puan): 2013: +2.06, 2014: +1.77, 2015: +1.44.

### Duyarlılık analizi (2015 havuzu, geriye dönük senaryo)

PD stres çarpanı ve fonlama maliyeti değiştikçe **gerçekleşen** getiri (%). Ortalama PD sınırı her satırda stres sonrası havuz ortalamasına eşitlenmiştir.

| Strateji | Fonlama %0 | Fonlama %2 | Fonlama %4 |
|---|---:|---:|---:|
| Rastgele seçim (20 tekrar ort.) | 6.83 | 3.75 | 0.67 |
| Düşük faiz önce (LC notu) | 7.16 | 4.07 | 0.99 |
| Düşük risk önce (PD modeli) | 7.72 | 4.64 | 1.56 |
| MILP (stres 1) | 7.95 | 4.87 | 1.79 |
| MILP (stres 1.15) | 8.10 | 5.03 | 1.93 |
| MILP (stres 1.3) | 8.16 | 5.08 | 2.00 |
| MILP (stres 1.5) | 8.72 | 5.64 | 2.56 |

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
