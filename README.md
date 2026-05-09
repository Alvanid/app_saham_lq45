# Aplikasi Prediksi Harga Saham LQ45 (ANN + Backprop) 

Repo ini berisi backend **FastAPI** + model **TensorFlow/Keras** untuk memprediksi **closing price** saham LQ45, serta frontend **Flutter** untuk visualisasi dan download laporan.

## Status
- Struktur folder & file akan dibuat sesuai spesifikasi.

## Fitur Utama
- Ambil dataset otomatis dari Yahoo Finance (yfinance)
- Preprocessing: MinMaxScaler + sliding window
- Training ANN backpropagation (2 hidden layers, ReLU, Adam, MSE)
- Early stopping + model checkpoint
- Prediksi realtime via API
- Evaluasi: MSE, RMSE, MAE, akurasi
- Export laporan CSV & PDF
- Chart multi-timeframe: 1D/1M/1Y/5Y + indikator MA/EMA/RSI/MACD/Bollinger
- Logging + validation + error handling
- Testing (unit, integration, API, blackbox, performance) 

## API Documentation
- FastAPI Swagger UI akan tersedia di: `/docs`
- OpenAPI spec: `/openapi.json`

