# TODO - Aplikasi Prediksi Saham LQ45 (ANN + FastAPI)

## Step 1 — Struktur Proyek
- [ ] Buat folder: backend/, frontend/, datasets/, exported_reports/, saved_models/, notebooks/, testing/
- [ ] Buat folder backend: model/, routes/, services/, training/, reports/, charts/, tests/, logs/, utils/

## Step 2 — Konfigurasi & Dependensi
- [ ] Buat requirements.txt
- [ ] Buat .env.example
- [ ] Buat pytest.ini
- [ ] Buat Dockerfile + docker-compose.yml

## Step 3 — Backend FastAPI
- [x] Implement `backend/app.py` basic endpoints (existing)
- [ ] Implement routes sesuai endpoint requirement
- [ ] Implement services:
  - [ ] Yahoo Finance fetch (yfinance) + caching
  - [ ] Preprocessing: MinMaxScaler + sliding window
  - [ ] Training pipeline ANN backprop (TF/Keras)
  - [ ] Inference + multi-saham prediction
- [ ] Implement model load/save/checkpoint/early stopping
- [ ] Implement evaluasi metrik: MSE, RMSE, MAE, akurasi
- [ ] Implement export CSV dan PDF (wire exporters)
- [ ] Implement chart generator multi-timeframe (1D/1M/1Y/5Y) + indikator (MA/EMA/RSI/MACD/Bollinger)
- [ ] Implement logging (loguru) + error logging
- [ ] Implement startup validation + /health + retry/timeout wrapper

## Step 4 — Testing
- [ ] Unit tests: preprocessing, prediction, CSV/PDF export, chart generation, DB connection
- [ ] Integration tests: endpoint + model loading + training + chart rendering
- [ ] API tests: httpx
- [ ] Blackbox tests: valid/invalid input, stress, response validation
- [ ] Performance tests: response < 3s, concurrent requests, basic resource monitoring

## Step 5 — Frontend Flutter (Placeholder tapi fungsional)
- [ ] Buat proyek Flutter minimal (atau folder src) untuk:
  - [ ] Dashboard saham + timeframe selector
  - [ ] Grafik historis + prediksi
  - [ ] Halaman prediksi realtime
  - [ ] Tombol download CSV/PDF
- [ ] Integrasi HTTP client ke backend

## Step 6 — Dokumentasi
- [ ] README.md: instalasi, run dev, run tests, env setup, API docs
- [ ] Contoh request/response endpoint

## Step 7 — Verifikasi
- [ ] Jalankan backend dan pastikan semua endpoint return JSON valid
- [ ] Jalankan pytest dan linter (jika ada)

## Step 8 — Patch “TAMBAHAN FILE APP.PY” (Reports wiring)
- [ ] Update `backend/app.py` or report endpoints wiring
- [ ] Replace `/reports/csv` and `/reports/pdf` stubs with real exporters

