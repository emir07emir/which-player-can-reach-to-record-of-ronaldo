"""
3. ADIM: Çift XGBoost Modeli Eğitimi (SENİN KODLAYACAĞIN KISIM 🎯)

Amaç:
-----
Bir futbolcunun t sezonundaki 34 özelliğine (`FEATURE_COLUMNS`) bakarak t+1 sezonundaki:
  1) Model 1 (`minutes_model`) -> Oynayacağı süreyi (`target_next_minutes`)
  2) Model 2 (`g90_model`)     -> 90 dakika başına golünü (`target_next_goals_per_90`)
tahmin etmek ve birleştirerek gelecek sezonki gol sayısını bulmak:
  Tahmini Gol = (Tahmini_Dakika / 90) * Tahmini_Gol_90

Nasıl Çalıştırılır?
-------------------
Aşağıdaki `TODO 1`, `TODO 2` ve `TODO 3` bölümlerini doldurduktan sonra terminalde:
    python src/train_xgboost.py
komutunu çalıştır. Script modellerini değerlendirecek, yıldız oyuncular üzerindeki
tahminlerini gösterecek ve modelleri `models/` klasörüne kaydedecek!
"""

import json
from pathlib import Path
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"


def main() -> None:
    # -------------------------------------------------------------------------
    # 1. VERİYİ YÜKLEME VE ZAMANSAL (TEMPORAL) TRAIN / TEST AYRIMI
    # -------------------------------------------------------------------------
    # Neden rastgele (random) train_test_split yapmıyoruz?
    # Çünkü zaman serisi / kariyer verisinde geçmiş sezonlarla (2012-2022) eğitip,
    # modelin hiç görmediği gelecek sezonları (2023 ve 2024 -> 2024/25 tahminleri)
    # test etmek gerçek dünya başarısını ölçmenin en doğru yoludur (veri sızıntısını önler).
    df = pd.read_csv(PROCESSED_DIR / "training_features.csv")
    feature_cols: list[str] = json.loads(
        (PROCESSED_DIR / "feature_columns.json").read_text(encoding="utf-8")
    )

    print(f"Toplam eğitim satırı: {len(df):,} | Özellik sayısı: {len(feature_cols)}")

    train_df = df[df["season"] <= 2022].copy()
    test_df = df[df["season"] >= 2023].copy()

    # --- MODEL 1 (Dakika Tahmini) için X ve y ---
    X_train_min = train_df[feature_cols]
    y_train_min = train_df["target_next_minutes"]
    X_test_min = test_df[feature_cols]
    y_test_min = test_df["target_next_minutes"]

    # --- MODEL 2 (90 Dk Başına Gol Tahmini) için X ve y ---
    # Not: Sadece gelecek sezon >= 450 dk (en az 5 tam maç) oynayanlarda eğitiyoruz ki
    # "5 dakikada 1 gol = 18.0 gol/90" gibi şans eseri uç değerler modeli bozmasın.
    train_g90_df = train_df[train_df["valid_for_g90_model"] == 1]
    test_g90_df = test_df[test_df["valid_for_g90_model"] == 1]

    X_train_g90 = train_g90_df[feature_cols]
    y_train_g90 = train_g90_df["target_next_goals_per_90"]
    X_test_g90 = test_g90_df[feature_cols]
    y_test_g90 = test_g90_df["target_next_goals_per_90"]

    # =========================================================================
    # 🎯 TODO 1: DAKİKA TAHMİN MODELİNİ (minutes_model) TANIMLA VE EĞİT
    # =========================================================================
    # İpucu - Önerilen başlangıç hiperparametreleri:
    #   xgb.XGBRegressor(
    #       n_estimators=500,        # Ağaç sayısı
    #       learning_rate=0.04,      # Öğrenme hızı (küçük değer + çok ağaç genelde daha iyidir)
    #       max_depth=5,             # Ağaç derinliği (çok büyürse ezberler / overfit olur)
    #       subsample=0.8,           # Her ağaçta verinin %80'ini rastgele örnekle
    #       colsample_bytree=0.8,    # Her ağaçta özelliklerin %80'ini kullan
    #       min_child_weight=10,     # Yaprak düğümde gereken minimum örnek ağırlığı
    #       early_stopping_rounds=30,# Test hatası 30 tur iyileşmezse dur
    #       random_state=42,
    #       n_jobs=-1,
    #   )
    # Eğitirken:
    #   minutes_model.fit(
    #       X_train_min, y_train_min,
    #       eval_set=[(X_test_min, y_test_min)],
    #       verbose=50
    #   )
    minutes_model = xgb.XGBRegressor(
        n_estimators=500,
        learning_rate=0.04,
        max_depth=5,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=10,
        early_stopping_rounds=30,
        random_state=42,
        n_jobs=-1,
    )  # <-- Burayı xgb.XGBRegressor(...) ile değiştir ve .fit(...) çağır!
    minutes_model.fit(X_train_min, y_train_min, eval_set=[(X_test_min, y_test_min)], verbose=50)
    # =========================================================================
    # 🎯 TODO 2: 90 DK BAŞINA GOL MODELİNİ (g90_model) TANIMLA VE EĞİT
    # =========================================================================
    # İpucu: Gol/90 oranı dakikaya göre daha gürültülü bir hedeftir;
    # max_depth=4 veya 5, min_child_weight=15, learning_rate=0.03 gibi biraz daha
    # düzenlileştirilmiş (regularized) değerler deneyebilirsin!
    # Eğitirken X_train_g90, y_train_g90 ve eval_set=[(X_test_g90, y_test_g90)] kullan.
    g90_model = xgb.XGBRegressor(
        n_estimators=500,
        learning_rate=0.04,
        max_depth=5,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=10,
        early_stopping_rounds=30,
        random_state=42,
        n_jobs=-1,
    )  # <-- Burayı xgb.XGBRegressor(...) ile değiştir ve .fit(...) çağır!
    g90_model.fit(X_train_g90, y_train_g90, eval_set=[(X_test_g90, y_test_g90)], verbose=50)
    # Kontrol: Kullanıcı henüz TODO 1 ve TODO 2'yi doldurmadıysa rehber mesaj göster
    if minutes_model is None or g90_model is None:
        print("\n[!] Henüz TODO 1 ve TODO 2 tamamlanmadı!")
        print("Lütfen `src/train_xgboost.py` dosyasını açıp `minutes_model` ve `g90_model`")
        print("modellerini tanımlayıp `.fit(...)` ile eğittikten sonra tekrar çalıştır.")
        return

    # =========================================================================
    # 🎯 TODO 3: İKİ MODELİN TAHMİNLERİNİ BİRLEŞTİREREK SEZONLUK GOLÜ HESAPLA
    # =========================================================================
    # Tüm test seti (`X_test_min` -> test_df'in tamamı) üzerinde:
    # 1) `pred_minutes`: minutes_model.predict(X_test_min) -> negatif olamaz, np.clip(..., 0, 5500)
    # 2) `pred_g90`    : g90_model.predict(X_test_min)     -> negatif olamaz, np.clip(..., 0, 2.5)
    # 3) `pred_goals`  : (pred_minutes / 90.0) * pred_g90
    pred_minutes = np.clip(minutes_model.predict(X_test_min), 0, 5500)  # <-- Doldur
    pred_g90 = np.clip(g90_model.predict(X_test_min), 0, 2.5)     # <-- Doldur
    pred_goals = (pred_minutes / 90.0) * pred_g90    # <-- Doldur

    if pred_minutes is None or pred_g90 is None or pred_goals is None:
        print("\n[!] TODO 3 henüz tamamlanmadı! `pred_minutes`, `pred_g90` ve `pred_goals` hesapla.")
        return

    # -------------------------------------------------------------------------
    # 4. OTOMATİK DEĞERLENDİRME, ÖZELLİK ÖNEMİ VE MODEL KAYDI
    # -------------------------------------------------------------------------
    min_mae = mean_absolute_error(y_test_min, pred_minutes)
    min_rmse = root_mean_squared_error(y_test_min, pred_minutes)

    g90_test_preds = np.clip(g90_model.predict(X_test_g90), 0, 2.5)
    g90_mae = mean_absolute_error(y_test_g90, g90_test_preds)
    g90_rmse = root_mean_squared_error(y_test_g90, g90_test_preds)

    actual_goals = test_df["target_next_goals"].values
    

    goals_mae = mean_absolute_error(actual_goals, pred_goals)
    goals_rmse = root_mean_squared_error(actual_goals, pred_goals)

    # Hücum oyuncuları özelinde gol hatası
    att_mask = (test_df["position"] == "Attack").values
    att_goals_mae = mean_absolute_error(actual_goals[att_mask], pred_goals[att_mask])

    print("\n" + "=" * 65)
    print("TEST SETİ SONUÇLARI (2023 & 2024 Sezon Geçişleri)")
    print("=" * 65)
    print(f"1) Dakika Modeli   -> MAE: {min_mae:6.1f} dk   | RMSE: {min_rmse:6.1f} dk")
    print(f"2) Gol/90 Modeli   -> MAE: {g90_mae:6.3f} g/90 | RMSE: {g90_rmse:6.3f} g/90")
    print(f"3) Birleşik Gol    -> MAE: {goals_mae:6.2f} gol  | RMSE: {goals_rmse:6.2f} gol")
    print(f"   (Sadece Forvetler İçin Gol MAE: {att_goals_mae:.2f} gol)")

    # En önemli 8 özelliği yazdır
    print("\n--- Dakika Modeli En Önemli 8 Özellik ---")
    imp_min = pd.Series(minutes_model.feature_importances_, index=feature_cols).sort_values(ascending=False)
    for feat, val in imp_min.head(8).items():
        print(f"  {feat:<28}: {val:.4f}")

    print("\n--- Gol/90 Modeli En Önemli 8 Özellik ---")
    imp_g90 = pd.Series(g90_model.feature_importances_, index=feature_cols).sort_values(ascending=False)
    for feat, val in imp_g90.head(8).items():
        print(f"  {feat:<28}: {val:.4f}")

    # Yıldız oyuncular üzerinde örnek test tahminleri (2024 -> 2025/26 tahmini vs gerçekleşen)
    sample_stars = test_df[
        (test_df["season"] == 2024)
        & (
            test_df["name"].isin(
                [
                    "Erling Haaland",
                    "Kylian Mbappé",
                    "Harry Kane",
                    "Robert Lewandowski",
                    "Lamine Yamal",
                    "Mohamed Salah",
                    "Vinicius Junior",
                ]
            )
        )
    ].copy()
    if len(sample_stars) > 0:
        s_min = np.clip(minutes_model.predict(sample_stars[feature_cols]), 0, 5500)
        s_g90 = np.clip(g90_model.predict(sample_stars[feature_cols]), 0, 2.5)
        sample_stars["tahmin_dk"] = s_min.round(0).astype(int)
        sample_stars["tahmin_gol"] = ((s_min / 90.0) * s_g90).round(1)
        sample_stars["gercek_gol"] = sample_stars["target_next_goals"].astype(int)
        print("\n--- Yıldız Oyuncular 2025/26 Kulüp Sezonu Testi (Tahmin vs Gerçek) ---")
        print(
            sample_stars[["name", "next_age", "tahmin_dk", "tahmin_gol", "gercek_gol"]].to_string(
                index=False
            )
        )

    # Monte Carlo simülasyonunun gerçekçi varyans (belirsizlik) üretmesi için hata standart sapmaları
    min_residuals_std = float(np.std(y_test_min - pred_minutes))
    g90_residuals_std = float(np.std(y_test_g90 - g90_test_preds))

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    min_model_path = MODELS_DIR / "xgb_minutes.json"
    g90_model_path = MODELS_DIR / "xgb_goals_per_90.json"
    metrics_path = MODELS_DIR / "model_metrics.json"

    minutes_model.get_booster().save_model(min_model_path)
    g90_model.get_booster().save_model(g90_model_path)

    metrics_payload = {
        "minutes_mae": round(float(min_mae), 2),
        "minutes_rmse": round(float(min_rmse), 2),
        "g90_mae": round(float(g90_mae), 4),
        "g90_rmse": round(float(g90_rmse), 4),
        "combined_goals_mae": round(float(goals_mae), 3),
        "combined_goals_rmse": round(float(goals_rmse), 3),
        "attackers_goals_mae": round(float(att_goals_mae), 3),
        "minutes_residual_std": round(min_residuals_std, 2),
        "g90_residual_std": round(g90_residuals_std, 4),
        "feature_columns": feature_cols,
    }
    metrics_path.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

    print(f"\n[OK] Modeller başarıyla kaydedildi:")
    print(f"  -> {min_model_path}")
    print(f"  -> {g90_model_path}")
    print(f"  -> {metrics_path}")


if __name__ == "__main__":
    main()
