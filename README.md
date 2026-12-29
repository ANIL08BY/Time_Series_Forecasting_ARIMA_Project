---
license: mit
tags:
  - time-series
  - forecasting
  - arima
  - sarimax
  - lstm
  - deep-learning
  - finance
  - google-stock
  - streamlit
library_name: statsmodels
---

# 📈 Time Series Forecasting with ARIMA — Google (GOOGL) Stock Price Prediction

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://anil-time-series-forecasting-arima-project.streamlit.app/)
[![Hugging Face Models](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Model%20Hub-yellow)](https://huggingface.co/Anl08By/Time_Series_Forecasting_ARIMA_Project/tree/main)
[![GitHub Repo](https://img.shields.io/badge/GitHub-Repository-181717?logo=github)](https://github.com/ANIL08BY/Time_Series_Forecasting_ARIMA_Project)

Bu projede, **Google (Alphabet Inc. - GOOGL)** hisse senedinin günlük borsa verileri kullanılarak uçtan uca bir **Zaman Serileri Analizi (Time Series Analysis)** ve **Gelecek Fiyat Tahmini (Forecasting)** gerçekleştirilmiştir. Finansal zaman serisi bileşenleri ayrıştırılmış, alan bilgisine uygun özellik mühendisliği ve aykırı değer stratejisi uygulanmış; istatistiksel modeller (**ARIMA**, **SARIMAX**) ile derin öğrenme (**LSTM**) mimarisi karşılaştırılarak canlı bir **Streamlit** karar destek uygulamasına dönüştürülmüştür.

---

## 🔗 Proje Bağlantıları

* 🚀 **Canlı Streamlit Uygulaması:** [https://anil-time-series-forecasting-arima-project.streamlit.app/](https://anil-time-series-forecasting-arima-project.streamlit.app/)
* 🤗 **Hugging Face Model Havuzu:** [https://huggingface.co/Anl08By/Time_Series_Forecasting_ARIMA_Project/tree/main](https://huggingface.co/Anl08By/Time_Series_Forecasting_ARIMA_Project/tree/main)
* 💻 **GitHub Deposu:** [https://github.com/ANIL08BY/Time_Series_Forecasting_ARIMA_Project](https://github.com/ANIL08BY/Time_Series_Forecasting_ARIMA_Project)
* 📊 **Kaggle Veri Seti:** [Google Stock Data (`varpit94/google-stock-data`)](https://www.kaggle.com/datasets/varpit94/google-stock-data)

---

## 🎯 Proje Özeti ve Metodoloji

1. **Veri Hazırlığı ve Otomatik Çekim:** Veri seti `kagglehub` aracılığıyla doğrudan Kaggle üzerinden çekilmiş, `Date` sütunu `datetime` formatına dönüştürülerek kronolojik işlem günü sırası oluşturulmuş ve ileri/geri doldurma (`ffill` / `bfill`) ile süreklilik korunmuştur.
2. **Finansal Özellik Mühendisliği (Feature Engineering):**
   * `Price_Spread` (`High - Low`): Gün içi en yüksek ve en düşük fiyat farkı (günlük oynaklık marjı).
   * `Daily_Return`: Günlük yüzdesel kapanış getiri oranı (`%`).
   * `MA_7` ve `MA_30`: Kısa (7 iş günü) ve orta vadeli (30 iş günü) hareketli ortalamalar.
   * `Lag_1`: Bir önceki işlem gününün gecikmeli kapanış fiyatı.
3. **Alan Bilgisine Uygun Aykırı Değer (Outlier) Yönetimi:**
   * İşlem günü adımlarını koparmamak adına hiçbir satır silinmemiştir.
   * `Close` fiyat serisindeki üst değerler şirketin gerçek ekonomik büyüme trendi olduğundan korunmuş; bilanço ve makro şok günlerinden kaynaklanan `Price_Spread`, `Daily_Return` ve `Volume` uç değerlerine **1.5 * IQR Çeyreklik Baskılama (`clip`)** uygulanmıştır.
4. **Ayrıştırma ve Durağanlık Analizi:** Yıllık 252 borsa işlem günü periyodu (`period=252`) ile çarpımsal ayrıştırma (`seasonal_decompose`) yapılmış; **Augmented Dickey-Fuller (ADF)** testi ile ham serinin durağan olmadığı doğrulanarak birinci fark (`d = 1`) ile durağanlık sağlanmıştır.
5. **Modelleme ve Karşılaştırma:** Kronolojik olarak ayrılan son **60 işlem günü** test seti üzerinde:
   * `ARIMA(5, 1, 0)`
   * `SARIMAX(1, 1, 1)(1, 0, 1, 5)` (5 günlük borsa haftası döngüsü)
   * `Sequential LSTM` (Yalnızca eğitim verisi üzerinde fit edilmiş `MinMaxScaler` ile 1-gün adımlı tahmin)
   modelleri `RMSE`, `MAE` ve `MAPE (%)` metrikleriyle karşılaştırılmıştır.

---

## 📦 Kaydedilen Model Dosyaları (Hugging Face Hub)

Eğitilen tüm modeller ve ölçekleyici nesneleri [Hugging Face Model Hub](https://huggingface.co/Anl08By/Time_Series_Forecasting_ARIMA_Project/tree/main) üzerinde barındırılmaktadır:

* `arima_test_model.pkl`: Eğitim/Test karşılaştırması için eğitilen `ARIMA(5,1,0)` modeli.
* `sarimax_test_model.pkl`: 5 iş günü mevsimselliğine sahip `SARIMAX` test modeli.
* `arima_full_model.pkl`: Tüm geçmiş veri üzerinde eğitilen nihai ileriye dönük tahmin modeli.
* `minmax_scaler.pkl`: Veri sızıntısını önlemek üzere yalnızca eğitim setinde fit edilmiş ölçekleyici.
* `lstm_model.keras`: Kısa vadeli fiyat takibi yapan derin öğrenme (`LSTM`) modeli.

---

## 🖥️ Streamlit Uygulaması Özellikleri

* **🔮 Dinamik Gelecek Fiyat Tahmini:** Seçilebilir iş günü ufku (5 – 90 iş günü) için ileriye dönük `ARIMA` fiyat projeksiyonu ve indirilebilir tahmin tablosu.
* **🤖 LSTM 1-Gün İleri Simülatör:** Yan menüden girilen güncel kapanış fiyatına göre ertesi iş günü için anlık `LSTM` fiyat tahmini.
* **📊 Model Karşılaştırma Paneli:** Son 60 işlem gününde gerçek fiyatlar ile `ARIMA`, `SARIMAX` ve `LSTM` tahminlerinin etkileşimli Plotly grafiği ve hata metrikleri (`RMSE`, `MAE`, `MAPE`).
* **🔍 EDA ve Hareketli Ortalamalar:** `Close`, `MA_7` ve `MA_30` trend takip analizleri.

---

## ⚙️ Yerel Kurulum ve Çalıştırma

```bash
# 1. Depoyu klonlayın
git clone https://github.com/ANIL08BY/Time_Series_Forecasting_ARIMA_Project.git
cd Time_Series_Forecasting_ARIMA_Project

# 2. Gerekli kütüphaneleri yükleyin
pip install -r requirements.txt

# 3. Streamlit uygulamasını başlatın
streamlit run app.py
```

---

## 📁 Depo Yapısı

```text
Time_Series_Forecasting_ARIMA_Project/
├── app.py                                                  # Canlı Streamlit web uygulaması
├── Time_Series_Forecasting_ARIMA_Project_Solution.ipynb    # Uçtan uca analiz ve modelleme Notebook'u
├── requirements.txt                                        # Python bağımlılıkları
├── .gitignore                                              # Git hariç tutma kuralları
└── README.md                                               # Proje dokümantasyonu
```