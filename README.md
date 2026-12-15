# Container Throughput Forecasting — ARIMAX & SARIMAX (240-Month Recursive Horizon)

![Python](https://img.shields.io/badge/Python-3.11%2B-blue?logo=python&logoColor=white)
![statsmodels](https://img.shields.io/badge/statsmodels-0.15-0F766E)
![pmdarima](https://img.shields.io/badge/pmdarima-2.1.1-7C3AED)
![Models](https://img.shields.io/badge/Target%20Models-12%20Series%20%C3%97%204%20Options-C2410C)
![Horizon](https://img.shields.io/badge/Forecast%20Horizon-240%20Months%20(2026--2045)-1D4ED8)

Modular statistical time-series modeling and **240-month (20-year) recursive forecasting** pipeline for **12 monthly container throughput series** and **3 regional GDP (PDRB) exogenous variables** (`datasets/dataset.csv`, 60 monthly observations: **January 2021 – December 2025**).

Proyek ini membangun dan membandingkan secara sistematis **4 keluarga model** (2 Non-Seasonal + 2 Seasonal) tanpa menghapus opsi model yang sudah ada, dilengkapi diagnosis stasioneritas varians (*Box-Cox Guerrero*) & rata-rata (*ADF/KPSS*), identifikasi musiman formal (*STL, Kruskal-Wallis, ACF/PACF lag 12/24, OCSB/Canova-Hansen*), *backtest holdout* 12 bulan, uji diagnostik residual, *forecasting* rekursif 240 bulan, serta propagasi **Confidence Interval 95%**.

---

## Daftar Isi

1. [Ringkasan Eksekutif & Pemetaan Variabel](#1-ringkasan-eksekutif--pemetaan-variabel)
2. [Perbandingan Keempat Model (Inti Evaluasi)](#2-perbandingan-keempat-model-inti-evaluasi)
   - [2.1 Matriks Konseptual & Metodologis 4 Model](#21-matriks-konseptual--metodologis-4-model)
   - [2.2 Benchmark Agregat 4 Model (12 Target)](#22-benchmark-agregat-4-model-12-target)
   - [2.3 Perbandingan Lengkap per Target (Order, AICc, MAPE, Ljung-Box & Proyeksi 2045)](#23-perbandingan-lengkap-per-target-order-aicc-mape-ljung-box--proyeksi-2045)
   - [2.4 Perbandingan 4 Model Variabel Eksogen PDRB](#24-perbandingan-4-model-variabel-eksogen-pdrb)
3. [Model Terbaik Terpilih & Proyeksi 240 Bulan (2026–2045)](#3-model-terbaik-terpilih--proyeksi-240-bulan-20262045)
4. [Metodologi Statistik & Diagnosis Data](#4-metodologi-statistik--diagnosis-data)
5. [Struktur Repositori](#5-struktur-repositori)
6. [Instalasi & Reproduksibilitas](#6-instalasi--reproduksibilitas)

---

## 1. Ringkasan Eksekutif & Pemetaan Variabel

Setiap grup terminal petikemas dimodelkan secara terpisah menggunakan variabel eksogen **PDRB regional** yang sesuai:

| Grup Terminal | Variabel Eksogen | 4 Seri Target per Grup (Total 12 Model) |
| :--- | :--- | :--- |
| **TE** | `PDRB-TE` | `TE-D-B`, `TE-D-M`, `TE-L-E`, `TE-L-I` |
| **TPE** | `PDRB-TPE` | `TPE-D-B`, `TPE-D-M`, `TPE-L-E`, `TPE-L-I` |
| **TPR** | `PDRB-TPR` | `TPR-D-B`, `TPR-D-M`, `TPR-L-E`, `TPR-L-I` |

> **Catatan Pemetaan:** `TPR-D-B` dipetakan ke `PDRB-TPR` agar konsisten dengan struktur 3 grup × 4 target = 12 model ARIMAX/SARIMAX.

![Historical Overview of 12 Target Series](output/eda/eda_targets_overview.png)

---

## 2. Perbandingan Keempat Model (Inti Evaluasi)

Karena `pmdarima.auto_arima` hanya mendukung pencarian orde lag **kontigu/padat** $(p, d, q)$ dan tidak mendukung *subset lag* jarang, proyek ini menyediakan dan mengevaluasi **4 opsi model lengkap** secara berdampingan pada setiap seri yang teridentifikasi musiman (dan 2 opsi non-seasonal pada seri non-musiman `TE-D-B`).

### 2.1 Matriks Konseptual & Metodologis 4 Model

| Dimensi Perbandingan | Opsi 1: Auto-ARIMAX | Opsi 2: Subset-ARIMAX | Opsi 3: Auto-SARIMAX | Opsi 4: Subset-SARIMAX |
| :--- | :--- | :--- | :--- | :--- |
| **Tipe Musiman** | Non-Seasonal | Non-Seasonal | Seasonal ($m = 12, D = 0$) | Seasonal ($m = 12, D = 0$) |
| **Engine / Pustaka** | `pmdarima.auto_arima` + `SARIMAX` | `statsmodels.SARIMAX` | `pmdarima.auto_arima` + `SARIMAX` | `statsmodels.SARIMAX` |
| **Struktur Lag** | Lag kontigu padat $(p, d, q)$ | Lag jarang aditif $(\mathbf{p}_{\text{sub}}, d, \mathbf{q}_{\text{sub}})$ dari plot ACF/PACF ($\le 12$) | Lag kontigu + musiman multiplikatif $(p,d,q)\times(P,0,Q)_{12}$ | Lag jarang ACF/PACF ($<12$) + musiman multiplikatif $(\mathbf{p}_{\text{sub}},d,\mathbf{q}_{\text{sub}})\times(P,0,Q)_{12}$ |
| **Parsimoni Parameter** | Sedang (harus mengestimasi semua lag $1\dots p$) | **Tinggi** (hanya lag signifikan) | Tinggi (orde kecil + musiman) | **Tertinggi** (hemat parameter di non-seasonal & seasonal) |
| **Penangkapan Pola Tahunan** | Lemah (terbatas di $p, q \le 4$) | Cukup baik (aditif di lag 12) | **Sangat Baik** (interaksi multiplikatif lag 11–13) | **Sangat Baik** (interaksi multiplikatif + lag spesifik mis. lag 8) |
| **Kelebihan Utama** | Otomatis penuh, cepat sebagai *baseline* | Mengungguli Auto-ARIMAX di 12/12 target; menangkap lag 6 & 12 tanpa lag antara | Menuntaskan autokorelasi musiman & menurunkan MAPE drastis | Rata-rata AICc & MAPE *holdout* terbaik secara keseluruhan |
| **Keterbatasan** | Gagal *white noise* pada 5/12 target musiman | Gagal *white noise* pada 3 seri TPR bermusiman kuat | Tidak dapat melewati lag non-signifikan (mis. AR lag `[8]` tanpa lag 1–7) | Ruang kandidat lebih kompleks sehingga butuh validasi akar ketat |

### 2.2 Benchmark Agregat 4 Model (12 Target)

Perbandingan kuantitatif lintas keempat model menunjukkan **peningkatan monoton yang konsisten** dari model non-seasonal padat hingga model seasonal berbasis *subset lag*:

| Keluarga Model | Jumlah Target | Lulus *White Noise* (Ljung-Box L12, $p \ge 0{,}05$) | Rata-rata $\Delta\text{AICc}$ vs. Auto-ARIMAX | Median $\Delta\text{AICc}$ vs. Auto-ARIMAX | Rata-rata In-Sample MAPE (11 Seasonal) | Rata-rata Holdout 12m MAPE (11 Seasonal) | Rata-rata Holdout 12m MAPE (TPE + TPR) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. Auto-ARIMAX** *(Baseline)* | 12 | 7 / 12 (58.3%) | `0.00` | `0.00` | 7.89% | 9.41% | 6.03% |
| **2. Subset-ARIMAX** | 12 | 9 / 12 (75.0%) | `-9.60` | `-9.77` | 7.50% | 8.19% | 5.81% |
| **3. Auto-SARIMAX** *(Seasonal)* | 11\* | **11 / 11 (100.0%)** | `-21.98` | `-25.25` | 6.86% | 7.09% | 4.17% |
| **4. Subset-SARIMAX** *(Seasonal)* | 11\* | **11 / 11 (100.0%)** | **`-22.91`** | **`-25.25`** | **6.83%** | **7.04%** | **4.09%** |

*\*Target `TE-D-B` teridentifikasi non-seasonal secara formal (`KW p = 0.1119`, `ACF12 = +0.081`, `STL F_S = 0.380`), sehingga hanya dievaluasi pada 2 opsi non-seasonal (pemenang: `Subset-ARIMAX`).*

![4-Option Model Benchmark: Delta AICc & Holdout MAPE](output/summary/model_comparison_aicc_mape.png)

### 2.3 Perbandingan Lengkap per Target (Order, AICc, MAPE, Ljung-Box & Proyeksi 2045)

#### A. Perbandingan Spesifikasi & AICc (Semakin Kecil Semakin Baik)

| Target | Seas? | Auto-ARIMAX | Subset-ARIMAX | Auto-SARIMAX | Subset-SARIMAX | Model Terbaik |
| :--- | :---: | :--- | :--- | :--- | :--- | :---: |
| `TE-D-B` | Tidak | `(4,1,0)` — `14.27` | `([1,2],1,0)` — **`12.77`** | N/A | N/A | **Subset-ARIMAX** |
| `TE-D-M` | Ya | `(2,1,0)` — `-2.82` | `([1,2],1,0)` — `-5.21` | `(0,1,1)x(1,0,1,12)` — **`-14.23`** | `(0,1,[1])x(1,0,1,12)` — **`-14.23`** | **Auto-SARIMAX**\* |
| `TE-L-E` | Ya | `(0,1,1)` — `1150.84` | `([1,2],1,[12])` — `1140.01` | `(0,1,1)x(0,0,1,12)` — **`1138.40`** | `(0,1,[1])x(0,0,1,12)` — **`1138.40`** | **Auto-SARIMAX**\* |
| `TE-L-I` | Ya | `(2,1,3)` — `1125.40` | `([1],1,[12])` — `1121.91` | `(1,1,1)x(0,0,1,12)` — **`1121.85`** | `([1],1,[1])x(0,0,1,12)` — **`1121.85`** | **Auto-SARIMAX**\* |
| `TPE-D-B` | Ya | `(1,1,1)` — `1246.28` | `([1,2],1,[12])` — `1237.56` | `(2,1,0)x(1,0,0,12)` — **`1221.04`** | `([1,2],1,0)x(1,0,0,12)` — **`1221.04`** | **Auto-SARIMAX**\* |
| `TPE-D-M` | Ya | `(1,1,3)` — `1258.51` | `([1,2],1,[12])` — `1236.94` | `(1,1,1)x(1,0,0,12)` — `1220.86` | `([8],1,[1])x(1,0,0,12)` — **`1218.33`** | **Subset-SARIMAX** |
| `TPE-L-E` | Ya | `(0,1,2)` — `1216.82` | `([1],1,[1,6,12])` — `1199.80` | `(1,1,1)x(1,0,0,12)` — **`1190.12`** | `([1],1,[1])x(1,0,0,12)` — **`1190.12`** | **Auto-SARIMAX**\* |
| `TPE-L-I` | Ya | `(1,1,1)` — `1195.45` | `([1],1,[1])` — `1193.86` | `(1,1,1)x(1,0,0,12)` — `1195.22` | `([1],1,[1])x(2,0,0,12)` — **`1188.07`** | **Subset-SARIMAX** |
| `TPR-D-B` | Ya | `(0,1,4)` — `1215.05` | `([6],1,[1,6])` — `1206.70` | `(0,1,1)x(1,0,0,12)` — **`1188.68`** | `(0,1,[1])x(1,0,0,12)` — **`1188.68`** | **Auto-SARIMAX**\* |
| `TPR-D-M` | Ya | `(2,1,3)` — `1257.83` | `([2],1,[1])` — `1245.29` | `(1,1,1)x(2,0,0,12)` — **`1207.32`** | `([1],1,[1])x(2,0,0,12)` — **`1207.32`** | **Auto-SARIMAX**\* |
| `TPR-L-E` | Ya | `(2,1,2)` — `1318.81` | `([1],1,[12])` — `1302.48` | `(0,1,1)x(1,0,0,12)` — **`1287.53`** | `(0,1,[1])x(1,0,0,12)` — **`1287.53`** | **Auto-SARIMAX**\* |
| `TPR-L-I` | Ya | `(4,1,0)` — `1336.33` | `(0,1,[1,12])` — `1325.45` | `(0,1,1)x(1,0,1,12)` — `1319.90` | `(0,1,[1])x(2,0,0,12)` — **`1319.42`** | **Subset-SARIMAX** |

*\*Pada 8 target bertanda bintang, `Auto-SARIMAX` dan `Subset-SARIMAX` konvergen ke spesifikasi matematis yang identik (lag `[1]` setara orde padat `1`). Pada 3 target (`TPE-D-M`, `TPE-L-I`, `TPR-L-I`), **Subset-SARIMAX** secara unik mengungguli `Auto-SARIMAX`.*

#### B. Perbandingan Holdout 12m MAPE (%), Uji White Noise Ljung-Box L12 ($p$), & Proyeksi 2045-12

| Target | Holdout MAPE: Auto-NS / Sub-NS / Auto-S / Sub-S | Ljung-Box L12 $p$: Auto-NS / Sub-NS / Auto-S / Sub-S | Proyeksi 2045-12: Auto-NS / Sub-NS / Auto-S / Sub-S |
| :--- | :---: | :---: | :---: |
| `TE-D-B` | 38.04% / **27.11%** / N/A / N/A | 0.333 / **0.404** / N/A / N/A | 55,311 / **17,059** / N/A / N/A |
| `TE-D-M` | 31.04% / **25.98%** / 27.37% / 27.37% | 0.619 / 0.623 / **0.998** / **0.998** | 86,807 / 95,367 / **95,567** / **95,567** |
| `TE-L-E` | 13.69% / 10.58% / **10.43%** / **10.43%** | 0.058 / 0.708 / **0.722** / **0.722** | 105,749 / 111,051 / **119,813** / **119,813** |
| `TE-L-I` | 10.59% / 7.13% / **6.84%** / **6.84%** | 0.364 / 0.174 / **0.279** / **0.279** | 154,937 / 183,336 / **170,318** / **170,318** |
| `TPE-D-B` | 6.53% / 7.82% / **5.14%** / **5.14%** | 0.072 / 0.607 / **0.892** / **0.892** | 176,836 / 231,903 / **125,984** / **125,984** |
| `TPE-D-M` | 6.20% / 5.88% / **3.53%** / 3.71% | 0.000 / 0.410 / 0.311 / **0.738** | 170,889 / 257,011 / 195,106 / **161,387** |
| `TPE-L-E` | 7.21% / 6.35% / **3.70%** / **3.70%** | 0.000 / 0.819 / **0.732** / **0.732** | 174,561 / 148,414 / **136,030** / **136,030** |
| `TPE-L-I` | 6.72% / 6.53% / 6.46% / **5.53%** | 0.427 / 0.588 / 0.702 / **0.795** | 158,439 / 169,589 / 156,384 / **179,560** |
| `TPR-D-B` | 4.46% / 3.97% / **2.67%** / **2.67%** | 0.004 / 0.006 / **0.821** / **0.821** | 181,219 / 179,159 / **175,296** / **175,296** |
| `TPR-D-M` | 4.09% / 4.25% / **2.32%** / **2.32%** | 0.000 / 0.000 / **0.641** / **0.641** | 255,114 / 226,995 / **222,743** / **222,743** |
| `TPR-L-E` | 6.59% / 5.61% / **4.67%** / **4.67%** | 0.000 / 0.009 / **0.131** / **0.131** | 388,368 / 732,481 / **366,031** / **366,031** |
| `TPR-L-I` | 6.44% / 6.04% / **4.86%** / 5.02% | 0.140 / 0.370 / 0.789 / **0.804** | 491,224 / 431,218 / 433,189 / **431,854** |

### 2.4 Perbandingan 4 Model Variabel Eksogen PDRB

Ketiga variabel eksogen PDRB teridentifikasi bermusiman kuat ($F_S = 0{,}75\text{–}0{,}80$, $p < 0{,}0001$), sehingga seluruhnya dimodelkan dan dibandingkan pada **4 opsi** (`Auto-ARIMA`, `Subset-ARIMA`, `Auto-SARIMA`, `Subset-SARIMA`):

| Eksogen | Auto-ARIMA (AICc / MAPE / LB $p$) | Subset-ARIMA (AICc / MAPE / LB $p$) | Auto-SARIMA (AICc / MAPE / LB $p$) | Subset-SARIMA (AICc / MAPE / LB $p$) | Model Terbaik Terpilih |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `PDRB-TE` *(BC $\lambda=0$)* | `(3,1,2)`<br>-413.08 / 1.25% / 0.001 | `([3,6,9],1,0)`<br>-442.27 / 1.16% / 0.314 | `(1,1,2)x(1,0,0,12)`<br>-435.93 / 1.16% / 0.283 | **`([3],1,[3])x(1,0,1,12)`**<br>**-445.09 / 1.05% / 0.327** | **Subset-SARIMA** (`2045-12: 148,183`) |
| `PDRB-TPE` *(No BC)* | `(3,1,1)`<br>892.64 / 0.90% / 0.001 | `(0,1,[1,6,12])`<br>885.03 / 0.72% / 0.376 | **`(0,1,2)x(2,0,0,12)`**<br>**858.61 / 0.89% / 0.003** | `([1],1,[6])x(2,0,0,12)`<br>864.02 / 0.77% / 0.009 | **Auto-SARIMA** (`2045-12: 182,240`) |
| `PDRB-TPR` *(No BC)* | `(3,1,2)`<br>997.39 / 1.13% / 0.000 | **`([3,6,9],1,0)`**<br>**936.32 / 0.59% / 0.517** | `(0,1,2)x(1,0,0,12)`<br>961.53 / 0.59% / 0.082 | `(0,1,[3,6])x(1,0,0,12)`<br>937.50 / 0.66% / 0.569 | **Subset-ARIMA** (`2045-12: 409,692`) |

![Exogenous PDRB 240-Month Recursive Forecasts](output/exogenous/exog_forecasts_combined.png)

---

## 3. Model Terbaik Terpilih & Proyeksi 240 Bulan (2026–2045)

Seleksi **Model Terbaik** memilih model dengan **AICc terendah** di antara seluruh opsi tersedia yang lulus uji *white noise* Ljung-Box lag-12 ($p \ge 0{,}05$). Seluruh **12/12 model terbaik target lulus uji *white noise*** (`p = 0.131 – 0.998`):

| Target | Eksogen (Best) | BC ($\lambda$) | Model Terbaik | Spesifikasi | AICc | Holdout 12m MAPE | LB L12 $p$ | Aktual 2025-12 | Forecast 2035-12 | Forecast 2045-12 (95% CI) |
| :--- | :--- | :---: | :---: | :--- | :---: | :---: | :---: | ---: | ---: | ---: |
| `TE-D-B` | `PDRB-TE` *(Sub-S)* | `0.00` | **Subset-ARIMAX** | `ARIMAX([1, 2], 1, 0)` | 12.77 | 27.11% | 0.404 | 5,306 | 9,590 | 17,059 (462 – 629,907) |
| `TE-D-M` | `PDRB-TE` *(Sub-S)* | `0.00` | **Auto-SARIMAX**\* | `SARIMAX(0, 1, 1)x(1, 0, 1, 12)` | -14.23 | 27.37% | 0.998 | 5,471 | 24,001 | 95,567 (64,403 – 141,813) |
| `TE-L-E` | `PDRB-TE` *(Sub-S)* | `1.00` | **Auto-SARIMAX**\* | `SARIMAX(0, 1, 1)x(0, 0, 1, 12)` | 1138.40 | 10.43% | 0.722 | 42,581 | 69,824 | 119,813 (84,558 – 155,069) |
| `TE-L-I` | `PDRB-TE` *(Sub-S)* | `1.00` | **Auto-SARIMAX**\* | `SARIMAX(1, 1, 1)x(0, 0, 1, 12)` | 1121.85 | 6.84% | 0.279 | 49,007 | 90,636 | 170,318 (119,728 – 220,907) |
| `TPE-D-B` | `PDRB-TPE` *(Auto-S)* | `1.00` | **Auto-SARIMAX**\* | `SARIMAX(2, 1, 0)x(1, 0, 0, 12)` | 1221.04 | 5.14% | 0.892 | 112,412 | 126,928 | 125,984 (0 – 418,773) |
| `TPE-D-M` | `PDRB-TPE` *(Auto-S)* | `1.00` | **Subset-SARIMAX** | `SARIMAX([8], 1, [1])x(1, 0, 0, 12)` | 1218.33 | 3.71% | 0.738 | 111,189 | 134,845 | 161,387 (80,247 – 242,527) |
| `TPE-L-E` | `PDRB-TPE` *(Auto-S)* | `1.00` | **Auto-SARIMAX**\* | `SARIMAX(1, 1, 1)x(1, 0, 0, 12)` | 1190.12 | 3.70% | 0.732 | 87,956 | 110,730 | 136,030 (60,446 – 211,615) |
| `TPE-L-I` | `PDRB-TPE` *(Auto-S)* | `1.00` | **Subset-SARIMAX** | `SARIMAX([1], 1, [1])x(2, 0, 0, 12)` | 1188.07 | 5.53% | 0.795 | 94,984 | 135,875 | 179,560 (54,294 – 304,826) |
| `TPR-D-B` | `PDRB-TPR` *(Sub-NS)* | `1.00` | **Auto-SARIMAX**\* | `SARIMAX(0, 1, 1)x(1, 0, 0, 12)` | 1188.68 | 2.67% | 0.821 | 104,098 | 135,062 | 175,296 (161,396 – 189,195) |
| `TPR-D-M` | `PDRB-TPR` *(Sub-NS)* | `1.00` | **Auto-SARIMAX**\* | `SARIMAX(1, 1, 1)x(2, 0, 0, 12)` | 1207.32 | 2.32% | 0.641 | 125,288 | 168,644 | 222,743 (204,583 – 240,902) |
| `TPR-L-E` | `PDRB-TPR` *(Sub-NS)* | `1.00` | **Auto-SARIMAX**\* | `SARIMAX(0, 1, 1)x(1, 0, 0, 12)` | 1287.53 | 4.67% | 0.131 | 228,150 | 284,518 | 366,031 (332,957 – 399,105) |
| `TPR-L-I` | `PDRB-TPR` *(Sub-NS)* | `1.00` | **Subset-SARIMAX** | `SARIMAX(0, 1, [1])x(2, 0, 0, 12)` | 1319.42 | 5.02% | 0.804 | 273,583 | 329,781 | 431,854 (390,855 – 472,854) |

![Master Dashboard: Best-Model 240-Month Recursive Forecasts Across All 12 Targets](output/forecasts/forecast_master_dashboard_12_targets.png)

> **Catatan Skenario Bisnis `TPE-D-B`:** Secara statistik jangka pendek dan AICc, `SARIMAX(2,1,0)x(1,0,0,12)` (`trend='n'`) merupakan pemenang mutlak (`AICc=1221.04`, `MAPE=5.14%`, `LB p=0.892`), tetapi proyeksi 20 tahunnya mendatar (~126k). Apabila perencanaan kapasitas jangka panjang memerlukan skenario pertumbuhan searah PDRB, alternatif `Subset-ARIMAX([1,2],1,[12])` (tersimpan di `output/forecasts/subset_arimax/`) memproyeksikan ~232k pada 2045.

---

## 4. Metodologi Statistik & Diagnosis Data

### 4.1 Diagnosis Stasioneritas Varians (Box-Cox) & Rata-Rata (Differencing)
- **Varians (`utils/stationarity.py`):** Diuji dengan *Detrended Levene's Test* (5 blok tahunan) & *Breusch-Pagan Test* ($\alpha = 0{,}05$). Seri heteroskedastis ditransformasi menggunakan **Box-Cox metode Guerrero (1993)** (meminimalkan CV rasio $\sigma_i / \mu_i^{1-\lambda}$ antar blok musiman).
  - Sebanyak **3 dari 15 seri** (`PDRB-TE`, `TE-D-B`, `TE-D-M`) memerlukan Box-Cox ($\lambda = 0{,}00$ / log natural); pascatransformasi seluruh 15 seri lulus homoskedastisitas. Saat *forecasting*, diterapkan **exact inverse Box-Cox** ($g_\lambda^{-1}$) untuk titik prediksi dan batas CI 95%.
- **Rata-Rata:** Diuji dengan **ADF** & **KPSS**. Seluruh 15 seri adalah $I(1)$ dan mencapai stasioneritas penuh pada **first differencing ($d = 1$)** (`ADF p <= 0.0244`, `KPSS p = 0.10`).

### 4.2 Identifikasi Musiman Formal ($m = 12$) pada Seluruh 15 Seri (`utils/seasonality.py`)
Menggunakan protokol 4 kriteria (**STL $F_S \ge 0{,}60$**, **Kruskal-Wallis $p < 0{,}05$**, **ACF/PACF lag 12 atau 24 signifikan**, serta **OCSB/CH `nsdiffs > 0`**):
- **14 dari 15 seri** (seluruh 3 PDRB + 11 target) teridentifikasi **Seasonal ($m = 12$)**.
- **1 seri (`TE-D-B`)** teridentifikasi **Non-Seasonal** (`STL F_S = 0.380`, `KW p = 0.1119`, `ACF12 = +0.081`, `OCSB/CH = 0`).
- **Mengapa $D = 0$ pada SARIMA/SARIMAX?** Canova-Hansen menghasilkan $D = 0$ di seluruh 15 seri (OCSB $D = 0$ di 13/15 seri). Menetapkan $D = 0$ dengan komponen musiman stasioner $(P, 0, Q)_{12}$ menjamin perbandingan AICc *apples-to-apples* ($n_{\text{eff}} = 59$) sekaligus mencegah ledakan varians $O(h^3)$ pada CI 95% horizon 240 bulan.

![Formal Seasonality Identification Summary Across 12 Targets](output/seasonality/seasonality_summary_12_targets.png)

### 4.3 Engine Forecasting Rekursif 240 Horizon & Stabilitas Numerik (`utils/forecaster.py`)
- **Unit-Variance Scaling + Jacobian AICc:** Seluruh `SARIMAX` diestimasi pada target berskala varians satuan dengan koreksi Jacobian *log-likelihood* eksak ($-\,n_{\text{eff}}\ln(\text{scale})$) dan validasi ketat akar polinomial ($|r| > 1{,}001$) untuk mencegah ketidakstabilan numerik MLE.
- **Rekursif Eksplisit & Propagasi CI 95%:** Prediksi 240 bulan dijalankan langkah demi langkah via `extend()` dan terverifikasi terhadap rekursi analitis Kalman (`max_diff = 0.00e+00` di seluruh model). Varians 95% CI mempropagasi ketidakpastian eksogen: $\text{Var}_{\text{total}}(h) = \text{Var}(Y_h \mid \hat{X}) + \hat{\beta}_X^2\text{Var}(\hat{X}_h)$.

---

## 5. Struktur Repositori

```text
Forecast/
├── datasets/
│   └── dataset.csv                            # Dataset bulanan (2021-01 s.d. 2025-12)
├── utils/
│   ├── __init__.py
│   ├── config.py                              # Path direktori, pemetaan target-eksogen, & hyperparameter
│   ├── data_loader.py                         # Pembersihan data, parsing angka ribuan, & DatetimeIndex
│   ├── stationarity.py                        # Levene/BP, Box-Cox Guerrero + inverse, ADF/KPSS, differencing
│   ├── seasonality.py                         # Identifikasi musiman formal 4-kriteria (STL, KW, ACF12/24, OCSB/CH)
│   ├── diagnostics.py                         # Identifikasi lag ACF/PACF, Ljung-Box, Shapiro/JB, ARCH-LM, metrik
│   ├── forecaster.py                          # Engine forecasting rekursif 240 langkah + 95% CI & inverse Box-Cox
│   ├── exog_forecaster.py                     # Pemodelan 4-opsi PDRB (Auto/Subset ARIMA & SARIMA) + forecast 240m
│   ├── arimax_models.py                       # Auto-ARIMAX, Subset-ARIMAX, Auto-SARIMAX, Subset-SARIMAX & seleksi
│   ├── plotting.py                            # Visualisasi EDA, stasioneritas, musiman, ACF/PACF, residual & forecast
│   └── exporter.py                            # Ekspor CSV & laporan Excel multi-sheet (14 sheets)
├── models/                                    # 61 model tersimpan (*.joblib)
│   ├── exogenous/                             # 15 file (3 best + 3 x 4 opsi PDRB)
│   ├── auto_arimax/                           # 12 file Opsi 1 (Non-Seasonal)
│   ├── subset_arimax/                         # 12 file Opsi 2 (Non-Seasonal)
│   ├── auto_sarimax/                          # 11 file Opsi 3 (Seasonal)
│   └── subset_sarimax/                        # 11 file Opsi 4 (Seasonal)
├── output/                                    # 181 berkas plot, CSV & Excel
│   ├── eda/                                   # Plot eksplorasi & statistik deskriptif
│   ├── stationarity/                          # 15 plot stasioneritas + ringkasan CSV
│   ├── seasonality/                           # 15 plot STL/boxplot + ringkasan & CSV uji musiman
│   ├── acf_pacf/                              # 15 plot ACF/PACF lag signifikan + CSV
│   ├── exogenous/                             # Plot individual, 4-opsi, gabungan, & CSV forecast 240m PDRB
│   ├── diagnostics/                           # 46 plot diagnostik residual 4-panel
│   ├── forecasts/                             # Plot perbandingan 4-opsi per target, master dashboard, & CSV 240m
│   └── summary/                               # Perbandingan 4-opsi, grafik benchmark, & arimax_forecast_report.xlsx
├── main.py                                    # Orkestrator pipeline end-to-end
├── requirements.txt                           # Dependensi Python untuk virtual environment
├── .gitignore                                 # Aturan ignore Git (mengecualikan venv/ & cache)
└── README.md                                  # Dokumentasi proyek
```

---

## 6. Instalasi & Reproduksibilitas

### 6.1 Setup Virtual Environment
```powershell
git clone <url-repository-anda>
cd Forecast
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements.txt
```

### 6.2 Menjalankan Pipeline
```powershell
# Menjalankan pipeline lengkap dari awal (3 PDRB x 4 opsi + 12 target x 4 opsi + plot & Excel)
python -u main.py

# Memodelkan ulang 4 opsi PDRB (non-seasonal + seasonal) lalu menyegarkan forecast 240m seluruh 46 model target
python -u main.py --refresh-from-exog
```

### 6.3 Memuat Model Tersimpan (`.joblib`)
```python
import joblib

# Contoh memuat model eksogen PDRB-TE terbaik (Subset-SARIMA)
exog = joblib.load("models/exogenous/PDRB-TE_model.joblib")
print(exog["model_type"], exog["order_str"])

# Contoh memuat model target TPE-D-M terbaik (Subset-SARIMAX)
target = joblib.load("models/subset_sarimax/TPE-D-M_subset_sarimax.joblib")
print(target["order_str"], "Box-Cox:", target["boxcox_applied"], "lambda:", target["boxcox_lambda"])
print(target["fitted_res"].summary())
```
