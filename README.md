# BMM4111 Makine Öğrenmesi — Dönem Ödevi

Ames Housing veri kümesi üzerinde **tek veri, üç problem**: sınıflandırma, regresyon, kümeleme.

## Veri
- **Ames Housing** (Ames, Iowa konut satışları 2006–2010), 2930 gözlem, 80 özellik + `Sale_Price`.
- Kaynak: De Cock, D. (2011), *Journal of Statistics Education* 19(3). Kaggle "House Prices" yarışmasının da kaynağıdır.
- Notebook veriyi şu CSV kopyasından okur: `https://raw.githubusercontent.com/kirenz/datasets/master/ames.csv`

## Problemler
| Görev | Hedef | Modeller |
|---|---|---|
| Sınıflandırma | `Sale_Condition` ≠ Normal (anormal satış, %18) | Baseline, Lojistik Regresyon, MLP (ANN) |
| Regresyon | `Sale_Price` (log dönüşümlü eğitim, metrikler $) | Baseline, Ridge, Random Forest |
| Kümeleme | yok | KMeans (k=3), 9 sayısal özellik |

## Çalıştırma
1. `ML_Donem_Odevi.ipynb` dosyasını Google Colab'da aç (veya yerelde `pip install -r requirements.txt`).
2. *Çalışma zamanı → Tümünü çalıştır*. Süre ≈ 2-3 dakika.
3. Seed sabit (`SEED = 42`); aynı kütüphane sürümlerinde sonuçlar birebir aynıdır.
4. Rapordaki sonuçlar Google Colab'da şu sürümlerle üretilmiştir: scikit-learn 1.6.1, pandas 2.2.3, numpy 2.4.6
   
## Deney tasarımı (özet)
- Önce tek bir stratified train/test bölmesi (%80/%20); iki gözetimli görev aynı satırları kullanır.
- Imputer, scaler, one-hot ve karar eşiği yalnız eğitimden öğrenilir (`Pipeline` + `GridSearchCV`).
- Model/hiperparametre seçimi yalnız eğitim kümesinde 5-katlı CV ile; test yalnız nihai değerlendirmede.
- `Sale_Price` ve `Sale_Condition` hiçbir görevde özellik olarak kullanılmaz; `Sale_Type` hedefe vekil olduğu için sınıflandırmadan çıkarılmıştır.
