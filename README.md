# 991 Lab — Which Player Can Reach Cristiano Ronaldo's Goal Record?

> **English** | [Türkçe Aşağıda](#-türkçe--991-lab--ronaldonun-gol-rekoruna-kim-ulaşabilir)

An end-to-end **Machine Learning (Dual XGBoost)** & **Vectorized Monte Carlo Simulation** workbench that predicts which footballers have a statistical path to reaching or surpassing **Cristiano Ronaldo's 991-goal career benchmark**, paired with an interactive **TypeScript + CSS + AJAX (`fetch`)** editorial web application.

---

## Key Features

- **26,925-Player Database & Free Comparison:** Search across 26,925 footballers (from Transfermarkt 2012–2026 match appearances & international career records), build custom multi-player comparisons from scratch, and plot all selected career trajectories simultaneously against Ronaldo's age-by-age curve.
- **Dual XGBoost Architecture (`Minutes` × `Goals/90`):**
  1. `xgb_minutes.json`: Predicts next-season playing time (`target_next_minutes`) to capture physical workload, rotation, and age-related minute drop-off.
  2. `xgb_goals_per_90.json`: Predicts next-season finishing rate (`target_next_goals_per_90`, Test `MAE: 0.0784` goals/90; combined season goals `MAE: 1.827`).
- **Bayesian Shrinkage & Aging Curve Hybrid:** Stabilizes low-minute youth/cup samples toward positional priors while preserving proven superstar talent across 15+ simulated future seasons (preventing autoregressive tree mean-reversion collapse).
- **Vectorized Monte Carlo Engine (`2,000` – `10,000` Career Paths/Player):** Simulates annual Poisson goal scoring, stochastic injury shocks, international goal output, and late-career league transitions (34+ MLS / Saudi Pro League effect) in milliseconds using NumPy matrix batching.
- **Interactive `991 Lab` Editorial Workbench (TypeScript + CSS + Custom SVG + AJAX):** Live *What-If* scenario controls (Target Retirement Age `35–44`, Goal Pace Multiplier `75%–130%`, Injury Risk `0.40×–1.60×`), `P10–P90` confidence bands, age-matched duel cards, and dynamic crosshair tooltips.

## System Architecture

```text
which_player_can_reach_to_record_of_ronaldo/
├── archive/               # Raw Transfermarkt CSV datasets (1.89M match appearances, gitignored)
├── data/processed/        # Cleaned player-seasons, 34-feature ML tables & Ronaldo 991 benchmark
├── models/                # Trained Dual XGBoost models & evaluation metrics JSON
├── src/                   # Layer 1: Data Engineering, ML Training & Monte Carlo Engine (Python)
│   ├── benchmarks.py          # Cristiano Ronaldo 991-goal age curve & pre-2012 baseline offsets
│   ├── data_pipeline.py       # Match-to-season aggregation & data-driven league strength index
│   ├── feature_engineering.py # 34 lag, momentum, UCL share & aging curve features
│   ├── train_xgboost.py       # Temporal split (2012-2022 -> 2023-2024) Dual XGBoost training
│   └── monte_carlo.py         # Vectorized multi-year career simulator & leaderboard generator
├── backend/               # Layer 2: FastAPI REST Service
│   └── main.py                # /api/health, /api/players, /api/leaderboard, POST /api/compare
└── frontend/              # Layer 3: Vite + Vanilla TypeScript + CSS + AJAX + Interactive SVG
    ├── index.html
    └── src/
        ├── types.ts           # Strict TypeScript contracts for API payloads
        ├── api.ts             # AbortController-backed async fetch (AJAX) client
        ├── charts.ts          # Multi-player SVG trajectory renderer & collision-free labels
        ├── main.ts            # Search, custom roster builder, keyboard nav & What-If state
        └── styles.css         # 991 Lab editorial design system tokens & responsive layout
```

## Quick Start

### 1. Install Python Dependencies
```powershell
pip install -r requirements.txt
```

### 2. Run Data Pipeline & Train Models *(Optional if `data/processed/` and `models/` exist)*
```powershell
python src/data_pipeline.py
python src/feature_engineering.py
python src/train_xgboost.py
python src/monte_carlo.py
```

### 3. Start the FastAPI Backend (Port `8000`)
```powershell
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
```
Swagger API Docs: `http://127.0.0.1:8000/docs`

### 4. Start the TypeScript Frontend (Port `5173`)
```powershell
cd frontend
npm install
npm run dev
```
Open in browser: `http://localhost:5173`

---

# 🇹🇷 Türkçe — 991 Lab · Ronaldo'nun Gol Rekoruna Kim Ulaşabilir?

Aktif futbolcuların **Cristiano Ronaldo'nun 991 gollük kariyer rekoruna** ulaşma olasılıklarını tahmin eden uçtan uca **Makine Öğrenmesi (Çift XGBoost Modeli)**, **Vektörize Monte Carlo Simülasyonu** ve **TypeScript + CSS + AJAX (`fetch`)** tabanlı interaktif analiz laboratuvarı.

## Öne Çıkan Özellikler

- **26.925 Futbolculuk Veri Tabanı ve Serbest Çoklu Kıyaslama:** 2012–2026 Transfermarkt maç kayıtları ve milli takım istatistiklerinden oluşan 26.925 oyuncuyu anlık arayın; varsayılan listeyi tek tıkla temizleyip kendi seçtiğiniz futbolcuları (örn. *Arda Güler, Kenan Yıldız, Lamine Yamal* veya *Victor Osimhen, Mauro Icardi, Erling Haaland*) grafikte ve tabloda aynı anda karşılaştırın.
- **Çift XGBoost Mimarisi (`Oynanan Dakika` × `90 Dk Başına Gol`):**
  1. `xgb_minutes.json`: Yaşlanma, rotasyon ve fiziksel düşüşe bağlı olarak gelecek sezon oynanacak süreyi tahmin eder.
  2. `xgb_goals_per_90.json`: Oyuncunun form, mevki ve lig zorluğuna göre 90 dakika başına gol verimini tahmin eder (Test `Gol/90 MAE: 0.0784`, birleşik sezonluk gol `MAE: 1.827`).
- **Bayesian Yetenek Dengeleme & Yaşlanma Eğrisi:** Az süre alan genç/kupa oyuncularının uç sapmalarını mevki ortalamasına dengelerken, kanıtlanmış elit yıldızların 15+ yıllık simülasyonda yapay olarak kütle ortalamasına çökmesini önler.
- **Vektörize Monte Carlo Simülasyonu (`2.000` – `10.000` Kariyer Yolu):** Sakatlık şokları, Poisson gol dağılımı, milli takım gol katkısı ve 34+ yaş lig geçişlerini (MLS / Suudi Pro Ligi etkisi) NumPy matris vektörizasyonu ile milisaniyeler içinde hesaplar.
- **İnteraktif `991 Lab` Web Arayüzü (TypeScript + CSS + Özel SVG + AJAX):** Hedef Emeklilik Yaşı (`35–44`), Gol Temposu Çarpanı (`%75–%130`) ve Sakatlık Riski (`0,40×–1,60×`) kaydırıcılarıyla sayfa yenilenmeden canlı *What-If* analizi, `%80 güven aralığı (P10–P90)` koridoru ve yaş bazlı çoklu hover karşılaştırması sunar.

## Kurulum ve Çalıştırma

1. **Python paketlerini yükleyin:**
   ```powershell
   pip install -r requirements.txt
   ```
2. **Veri işleme ve model eğitimi *(hazır modeller mevcutsa atlayabilirsiniz)*:**
   ```powershell
   python src/data_pipeline.py
   python src/feature_engineering.py
   python src/train_xgboost.py
   python src/monte_carlo.py
   ```
3. **FastAPI sunucusunu başlatın (Port `8000`):**
   ```powershell
   python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
   ```
4. **TypeScript web arayüzünü başlatın (Port `5173`):**
   ```powershell
   cd frontend
   npm install
   npm run dev
   ```
   Tarayıcıda açın: `http://localhost:5173`
