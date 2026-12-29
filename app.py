import os
import glob
import joblib
import kagglehub
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import statsmodels.api as sm
from huggingface_hub import hf_hub_download
from statsmodels.tsa.arima.model import ARIMA
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, mean_absolute_percentage_error
from tensorflow.keras.models import load_model

# Sayfa yapılandırmasını ayarlıyoruz
st.set_page_config(page_title="Google Stock Forecasting (ARIMA & LSTM)", page_icon="📈", layout="wide")

HF_REPO_ID = "Anl08By/Time_Series_Forecasting_ARIMA_Project"
SUBFOLDER = "saved_models_google_stock"


# IQR yöntemiyle uç değerleri baskılayan yardımcı fonksiyon
def iqr_baskila(seri):
    q1 = seri.quantile(0.25)
    q3 = seri.quantile(0.75)
    iqr = q3 - q1
    return seri.clip(q1 - 1.5 * iqr, q3 + 1.5 * iqr)


# Hugging Face Hub üzerinden kök dizin veya alt klasör kontrolüyle dosya indiren fonksiyon
def hf_dosya_indir(filename):
    try:
        return hf_hub_download(repo_id=HF_REPO_ID, filename=filename)
    except Exception:
        return hf_hub_download(repo_id=HF_REPO_ID, filename=f"{SUBFOLDER}/{filename}")


# Kaggle veri setini indirip özellik mühendisliği adımlarını uyguluyoruz
@st.cache_data(show_spinner="Google (GOOGL) borsa verileri yükleniyor...")
def veriyi_yukle():
    dataset_path = kagglehub.dataset_download("varpit94/google-stock-data")
    csv_file = glob.glob(os.path.join(dataset_path, "*.csv"))[0]
    df = pd.read_csv(csv_file)

    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values("Date").reset_index(drop=True)
    df = df.ffill().bfill()

    # Finansal özellik mühendisliği değişkenleri
    df["Price_Spread"] = df["High"] - df["Low"]
    df["Daily_Return"] = (df["Close"].pct_change() * 100).fillna(0)
    df["MA_7"] = df["Close"].rolling(7).mean().bfill()
    df["MA_30"] = df["Close"].rolling(30).mean().bfill()
    df["Lag_1"] = df["Close"].shift(1).bfill()

    # Şok ve oynaklık değişkenlerine IQR baskılama uyguluyoruz
    for col in ["Price_Spread", "Daily_Return", "Volume"]:
        df[f"{col}_Clean"] = iqr_baskila(df[col])

    return df


# Eğitilmiş tüm modelleri Hugging Face Hub üzerinden belleğe yüklüyoruz
@st.cache_resource(show_spinner="Modeller Hugging Face Hub üzerinden yükleniyor...")
def modelleri_yukle(df):
    train_df = df.iloc[:-60]

    try:
        arima_test = joblib.load(hf_dosya_indir("arima_test_model.pkl"))
        sarimax_test = joblib.load(hf_dosya_indir("sarimax_test_model.pkl"))
        arima_full = joblib.load(hf_dosya_indir("arima_full_model.pkl"))
    except Exception:
        arima_test = ARIMA(train_df["Close"], order=(5, 1, 0)).fit()
        sarimax_test = sm.tsa.statespace.SARIMAX(
            train_df["Close"], order=(1, 1, 1), seasonal_order=(1, 0, 1, 5)
        ).fit(disp=False)
        arima_full = ARIMA(df["Close"], order=(5, 1, 0)).fit()

    try:
        scaler = joblib.load(hf_dosya_indir("minmax_scaler.pkl"))
    except Exception:
        scaler = MinMaxScaler().fit(train_df[["Close"]])

    lstm_path = hf_dosya_indir("lstm_model.keras")
    lstm_model = load_model(lstm_path, compile=False)

    return arima_test, sarimax_test, arima_full, scaler, lstm_model


df = veriyi_yukle()
arima_test, sarimax_test, arima_full, sc, lstm_model = modelleri_yukle(df)

# Başlık ve özet bilgi alanı
st.title("📈 Google (GOOGL) Stock Price Forecasting — ARIMA, SARIMAX & LSTM")
st.markdown(
    f"**Veri Seti:** Kaggle (`varpit94/google-stock-data`) | "
    f"**Model Havuzu:** [Hugging Face (`{HF_REPO_ID}`)](https://huggingface.co/{HF_REPO_ID})"
)

# Yan menü kontrolleri
st.sidebar.header("⚙️ Tahmin Parametreleri")
forecast_days = st.sidebar.slider("Gelecek İş Günü Sayısı (ARIMA)", min_value=5, max_value=90, value=30, step=5)
history_window = st.sidebar.slider("Grafikte Gösterilecek Geçmiş Gün", min_value=60, max_value=500, value=180, step=30)

st.sidebar.divider()
st.sidebar.subheader("🤖 LSTM 1-Gün İleri Simülatör")
last_close_val = float(df["Close"].iloc[-1])
custom_close = st.sidebar.number_input("Bugünkü Kapanış Fiyatı (USD)", min_value=1.0, value=round(last_close_val, 2))
scaled_input = sc.transform(np.array([[custom_close]])).reshape(1, 1, 1)
next_day_lstm = float(sc.inverse_transform(lstm_model.predict(scaled_input, verbose=0))[0, 0])
st.sidebar.metric("LSTM Ertesi İş Günü Tahmini", f"${next_day_lstm:,.2f}", f"{next_day_lstm - custom_close:+.2f} USD")

# Üst KPI metrik kartları
k1, k2, k3, k4 = st.columns(4)
k1.metric("Son Kapanış Fiyatı", f"${last_close_val:,.2f}", f"{df['Daily_Return'].iloc[-1]:+.2f}%")
k2.metric("30 Günlük Ortalama (MA_30)", f"${df['MA_30'].iloc[-1]:,.2f}")
k3.metric("Toplam İşlem Günü", f"{len(df):,}")
k4.metric("Tarih Aralığı", f"{df['Date'].iloc[0].year} – {df['Date'].iloc[-1].year}")

tab1, tab2, tab3 = st.tabs(["🔮 Gelecek Fiyat Tahmini", "📊 Model Karşılaştırması (Test)", "🔍 EDA & Özellik Mühendisliği"])

with tab1:
    st.subheader(f"Gelecek {forecast_days} İşlem Günü Kapanış Fiyatı Projeksiyonu")
    future_preds = np.asarray(arima_full.forecast(forecast_days))
    future_dates = pd.date_range(start=df["Date"].iloc[-1] + pd.Timedelta(days=1), periods=forecast_days, freq="B")

    fig_fut = go.Figure()
    recent_df = df.iloc[-history_window:]
    fig_fut.add_trace(go.Scatter(x=recent_df["Date"], y=recent_df["Close"], name="Geçmiş Kapanış", line=dict(color="#1f77b4")))
    fig_fut.add_trace(go.Scatter(x=future_dates, y=future_preds, name="ARIMA Tahmini", line=dict(color="#d62728", width=3)))
    fig_fut.update_layout(xaxis_title="Tarih", yaxis_title="Fiyat (USD)", hovermode="x unified")
    st.plotly_chart(fig_fut, use_container_width=True)

    fut_table = pd.DataFrame({"İş Günü Tarihi": future_dates.strftime("%Y-%m-%d"), "Tahmin Edilen Kapanış (USD)": np.round(future_preds, 2)})
    st.dataframe(fut_table, use_container_width=True)

with tab2:
    st.subheader("Son 60 İşlem Günü: Gerçek Fiyat vs ARIMA, SARIMAX ve LSTM")
    train_df = df.iloc[:-60]
    test_df = df.iloc[-60:]

    arima_p = np.asarray(arima_test.forecast(len(test_df)))
    sarimax_p = np.asarray(sarimax_test.forecast(len(test_df)))

    full_scaled = sc.transform(df[["Close"]])
    x_test = full_scaled[len(train_df) - 1 : -1].reshape(-1, 1, 1)
    lstm_p = sc.inverse_transform(lstm_model.predict(x_test, verbose=0)).flatten()

    metrics_df = pd.DataFrame({
        "Model": ["ARIMA(5,1,0)", "SARIMAX(1,1,1)(1,0,1,5)", "LSTM (1-Gün Adımlı)"],
        "RMSE": [
            np.sqrt(mean_squared_error(test_df["Close"], arima_p)),
            np.sqrt(mean_squared_error(test_df["Close"], sarimax_p)),
            np.sqrt(mean_squared_error(test_df["Close"], lstm_p))
        ],
        "MAE": [
            mean_absolute_error(test_df["Close"], arima_p),
            mean_absolute_error(test_df["Close"], sarimax_p),
            mean_absolute_error(test_df["Close"], lstm_p)
        ],
        "MAPE (%)": [
            mean_absolute_percentage_error(test_df["Close"], arima_p) * 100,
            mean_absolute_percentage_error(test_df["Close"], sarimax_p) * 100,
            mean_absolute_percentage_error(test_df["Close"], lstm_p) * 100
        ]
    })
    st.dataframe(metrics_df.style.format({"RMSE": "{:.2f}", "MAE": "{:.2f}", "MAPE (%)": "{:.2f}%"}), use_container_width=True)

    fig_cmp = go.Figure()
    fig_cmp.add_trace(go.Scatter(x=test_df["Date"], y=test_df["Close"], name="Gerçek Fiyat", line=dict(color="black", width=3)))
    fig_cmp.add_trace(go.Scatter(x=test_df["Date"], y=arima_p, name="ARIMA(5,1,0)", line=dict(color="red", dash="dash")))
    fig_cmp.add_trace(go.Scatter(x=test_df["Date"], y=sarimax_p, name="SARIMAX", line=dict(color="green", dash="dot")))
    fig_cmp.add_trace(go.Scatter(x=test_df["Date"], y=lstm_p, name="LSTM", line=dict(color="royalblue")))
    fig_cmp.update_layout(xaxis_title="Tarih", yaxis_title="Kapanış Fiyatı (USD)", hovermode="x unified")
    st.plotly_chart(fig_cmp, use_container_width=True)

with tab3:
    st.subheader("Kapanış Fiyatı ve Hareketli Ortalamalar (MA_7 & MA_30)")
    fig_ma = go.Figure()
    fig_ma.add_trace(go.Scatter(x=df["Date"], y=df["Close"], name="Close", opacity=0.6))
    fig_ma.add_trace(go.Scatter(x=df["Date"], y=df["MA_7"], name="MA_7"))
    fig_ma.add_trace(go.Scatter(x=df["Date"], y=df["MA_30"], name="MA_30"))
    fig_ma.update_layout(xaxis_title="Tarih", yaxis_title="Fiyat (USD)", hovermode="x unified")
    st.plotly_chart(fig_ma, use_container_width=True)

    st.dataframe(df.tail(15), use_container_width=True)
