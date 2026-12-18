"""
2. ADIM: Özellik Mühendisliği (Feature Engineering).

`data/processed/player_seasons.csv` tablosunu okur ve iki kritik çıktı üretir:
1. `data/processed/training_features.csv`:
   XGBoost modellerini eğitmek için Sezon(t) özelliklerinden -> Sezon(t+1) hedeflerini
   (`target_next_minutes`, `target_next_goals_per_90`, `target_next_goals`) eşleyen tablo.
2. `data/processed/active_player_states.csv`:
   Aktif futbolcuların en güncel sezon sonu (2025/26) özellik vektörleri.
   Monte Carlo simülasyonu ve Web arayüzü bu tabloyu başlangıç noktası olarak kullanır.
"""

import json
from pathlib import Path
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

# Hem XGBoost eğitiminde hem de Monte Carlo simülasyonunda birebir aynı sırayla kullanılacak özellikler
FEATURE_COLUMNS: list[str] = [
    # Yaş ve yaşlanma eğrisi (Aging Curve) özellikleri
    "next_age",
    "next_age_sq",
    "years_from_peak",
    "age_over_30",
    "age_over_34",
    # Mevki (One-Hot) ve fiziksel özellikler
    "is_centre_forward",
    "is_second_striker",
    "is_winger",
    "is_attacking_mid",
    "is_midfield",
    "is_defender",
    "height_in_cm",
    # Turnuva / Kulüp seviyesi bağlamı
    "league_strength",
    "ucl_share",
    # Son sezon (t) performansı
    "prev1_minutes",
    "prev1_games",
    "prev1_goals",
    "prev1_assists",
    "prev1_goals_per_90",
    "prev1_assists_per_90",
    # 1 yıl önceki sezon (t-1) performansı
    "prev2_minutes",
    "prev2_goals",
    "prev2_goals_per_90",
    "has_prev2",
    # 2 yıl önceki sezon (t-2) performansı
    "prev3_minutes",
    "prev3_goals",
    "prev3_goals_per_90",
    "has_prev3",
    # Çok yıllı ağırlıklı form ve ivme (momentum) özellikleri
    "weighted_3yr_goals_per_90",
    "weighted_3yr_minutes",
    "minutes_trend",
    "goals_p90_trend",
    "career_seasons_logged",
    "cum_dataset_club_goals",
]


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Sıralı `(player_id, season)` tablosu üzerinde gecikmeli (lag), hareketli ortalama
    ve yaşlanma eğrisi özelliklerini üretir.
    """
    df = df.sort_values(["player_id", "season"]).copy()

    # 1) Mevki kodlaması
    sub_pos = df["sub_position"].fillna("")
    pos = df["position"].fillna("")
    df["is_centre_forward"] = (sub_pos == "Centre-Forward").astype(int)
    df["is_second_striker"] = (sub_pos == "Second Striker").astype(int)
    df["is_winger"] = sub_pos.isin(["Left Winger", "Right Winger"]).astype(int)
    df["is_attacking_mid"] = (sub_pos == "Attacking Midfield").astype(int)
    df["is_midfield"] = ((pos == "Midfield") & (df["is_attacking_mid"] == 0)).astype(int)
    df["is_defender"] = (pos == "Defender").astype(int)

    # 2) Gelecek sezon (tahmin edilecek t+1 sezonu) yaşı ve yaşlanma kırılımları
    df["next_age"] = (df["age"] + 1.0).round(2)
    df["next_age_sq"] = (df["next_age"] ** 2).round(2)
    df["years_from_peak"] = (df["next_age"] - 26.5).abs().round(2)
    df["age_over_30"] = np.maximum(0.0, df["next_age"] - 30.0).round(2)
    df["age_over_34"] = np.maximum(0.0, df["next_age"] - 34.0).round(2)

    # 3) Mevcut sezon (prev1 = t)
    df["prev1_minutes"] = df["minutes_played"]
    df["prev1_games"] = df["games_played"]
    df["prev1_goals"] = df["goals"]
    df["prev1_assists"] = df["assists"]
    df["prev1_goals_per_90"] = df["goals_per_90"]
    df["prev1_assists_per_90"] = df["assists_per_90"]

    # 4) Geçmiş sezonlar (prev2 = t-1, prev3 = t-2) - Sadece ardışık takvim yıllarıysa eşle
    g = df.groupby("player_id")
    s_shift1 = g["season"].shift(1)
    s_shift2 = g["season"].shift(2)

    is_prev2_valid = s_shift1 == (df["season"] - 1)
    is_prev3_valid = s_shift2 == (df["season"] - 2)

    df["has_prev2"] = is_prev2_valid.astype(int)
    df["prev2_minutes"] = np.where(is_prev2_valid, g["minutes_played"].shift(1), 0.0)
    df["prev2_goals"] = np.where(is_prev2_valid, g["goals"].shift(1), 0.0)
    df["prev2_goals_per_90"] = np.where(is_prev2_valid, g["goals_per_90"].shift(1), 0.0)

    df["has_prev3"] = is_prev3_valid.astype(int)
    df["prev3_minutes"] = np.where(is_prev3_valid, g["minutes_played"].shift(2), 0.0)
    df["prev3_goals"] = np.where(is_prev3_valid, g["goals"].shift(2), 0.0)
    df["prev3_goals_per_90"] = np.where(is_prev3_valid, g["goals_per_90"].shift(2), 0.0)

    # 5) 3 yıllık güncellik ve dakika ağırlıklı gol/90 ile süre ortalaması
    # Ağırlıklar: Son sezon %55, 1 yıl önce %30, 2 yıl önce %15
    w1 = 0.55 * (df["prev1_minutes"] / 90.0).clip(lower=0.5)
    w2 = 0.30 * (df["prev2_minutes"] / 90.0) * df["has_prev2"]
    w3 = 0.15 * (df["prev3_minutes"] / 90.0) * df["has_prev3"]
    w_sum = (w1 + w2 + w3).clip(lower=1e-6)

    df["weighted_3yr_goals_per_90"] = (
        (w1 * df["prev1_goals_per_90"] + w2 * df["prev2_goals_per_90"] + w3 * df["prev3_goals_per_90"])
        / w_sum
    ).round(4)

    mw1 = 0.55
    mw2 = 0.30 * df["has_prev2"]
    mw3 = 0.15 * df["has_prev3"]
    mw_sum = mw1 + mw2 + mw3
    df["weighted_3yr_minutes"] = (
        (mw1 * df["prev1_minutes"] + mw2 * df["prev2_minutes"] + mw3 * df["prev3_minutes"]) / mw_sum
    ).round(1)

    # 6) İvme (Trend) ve deneyim
    df["minutes_trend"] = np.where(
        df["has_prev2"] == 1, df["prev1_minutes"] - df["prev2_minutes"], 0.0
    )
    df["goals_p90_trend"] = np.where(
        df["has_prev2"] == 1,
        (df["prev1_goals_per_90"] - df["prev2_goals_per_90"]).round(4),
        0.0,
    )
    df["career_seasons_logged"] = g.cumcount() + 1

    return df


def build_feature_datasets() -> None:
    print("[1/3] player_seasons.csv ve players_catalog.csv okunuyor...")
    seasons_df = pd.read_csv(PROCESSED_DIR / "player_seasons.csv")
    catalog_df = pd.read_csv(PROCESSED_DIR / "players_catalog.csv")

    print("[2/3] Gecikmeli (Lag), trend ve yaşlanma eğrisi özellikleri üretiliyor...")
    feat_df = add_engineered_features(seasons_df)

    # Hedef (Target) oluşturma: Sezon(t) -> Sezon(t+1)
    next_lookup = seasons_df[
        ["player_id", "season", "minutes_played", "goals", "goals_per_90"]
    ].copy()
    next_lookup["season"] = next_lookup["season"] - 1  # t+1 sezonunu t satırıyla eşlemek için
    next_lookup.rename(
        columns={
            "minutes_played": "target_next_minutes",
            "goals": "target_next_goals",
            "goals_per_90": "target_next_goals_per_90",
        },
        inplace=True,
    )

    train_df = feat_df[feat_df["season"] <= 2024].merge(
        next_lookup, on=["player_id", "season"], how="left"
    )

    # Eğer oyuncu t+1'de görünmüyor ama ileriki bir sezonda (t+2 vb.) tekrar görünüyorsa,
    # t+1'i sakatlık/kadro dışı (0 dakika) olarak tut; tamamen veri setinden çıktıysa (transfer/emeklilik) çıkar.
    player_max_season = seasons_df.groupby("player_id")["season"].max()
    train_df["player_max_season"] = train_df["player_id"].map(player_max_season)

    has_next_or_gap = train_df["target_next_minutes"].notna() | (
        train_df["season"] < train_df["player_max_season"]
    )
    train_df = train_df[has_next_or_gap].copy()

    train_df["target_next_minutes"] = train_df["target_next_minutes"].fillna(0.0)
    train_df["target_next_goals"] = train_df["target_next_goals"].fillna(0.0)
    train_df["target_next_goals_per_90"] = train_df["target_next_goals_per_90"].fillna(0.0)

    # Çok az süre alan gürültülü satırları filtrelemek için yardımcı bayrak:
    # Model 1 (Dakika) -> tüm satırları kullanır (prev1_minutes >= 180 olan anlamlı sezonlar)
    # Model 2 (Gol/90) -> gelecek sezon en az 450 dk (5 tam maç) oynayanlarda eğitilir ki
    #                     "3 dakikada 1 gol = 30.0 gol/90" gibi uç sapmalar modeli bozmasın!
    train_df = train_df[train_df["prev1_minutes"] >= 180].copy()
    train_df["valid_for_g90_model"] = (train_df["target_next_minutes"] >= 450).astype(int)

    keep_cols = (
        ["player_id", "name", "season", "position", "sub_position"]
        + FEATURE_COLUMNS
        + [
            "target_next_minutes",
            "target_next_goals_per_90",
            "target_next_goals",
            "valid_for_g90_model",
        ]
    )
    train_df = train_df[keep_cols].copy()

    print("[3/3] Aktif oyuncuların güncel (başlangıç) durum tablosu kaydediliyor...")
    # Her oyuncunun veri setindeki en son sezon satırını al
    latest_rows = feat_df.sort_values(["player_id", "season"]).groupby("player_id", as_index=False).last()
    active_states = latest_rows.merge(
        catalog_df[
            [
                "player_id",
                "date_of_birth",
                "current_club_name",
                "country_of_citizenship",
                "image_url",
                "market_value_in_eur",
                "dataset_club_goals",
                "missing_club_goals_adj",
                "total_career_goals",
                "is_active",
            ]
        ],
        on="player_id",
        how="inner",
    )

    # Avrupa dışına (MLS, Suudi Ligi, Brezilya vb.) 2023-2024'te transfer olan oyuncuların
    # yaşı 2022'de donmasın diye tüm oyuncuların başlangıç yaşını 2025/26 sezon sonuna (2026) hizala
    dob_dt = pd.to_datetime(active_states["date_of_birth"], errors="coerce")
    current_ref_date = pd.Timestamp("2026-01-01")
    true_current_age = ((current_ref_date - dob_dt).dt.days / 365.25).round(2)
    active_states["age"] = true_current_age.fillna(active_states["age"])
    active_states["age_int"] = np.floor(active_states["age"]).astype(int)
    active_states["next_age"] = (active_states["age"] + 1.0).round(2)
    active_states["next_age_sq"] = (active_states["next_age"] ** 2).round(2)
    active_states["years_from_peak"] = (active_states["next_age"] - 26.5).abs().round(2)
    active_states["age_over_30"] = np.maximum(0.0, active_states["next_age"] - 30.0).round(2)
    active_states["age_over_34"] = np.maximum(0.0, active_states["next_age"] - 34.0).round(2)
    # Aktiflik kriteri: 2024 veya 2025 sezonunda aktif kaydı olanlar (artı bilinen aktif yıldızlar)
    active_states["is_active"] = (
        (active_states["is_active"] == 1) & (active_states["age"] <= 41.5)
    ).astype(int)
    active_states.drop(columns=["date_of_birth"], inplace=True)

    train_out = PROCESSED_DIR / "training_features.csv"
    active_out = PROCESSED_DIR / "active_player_states.csv"
    meta_out = PROCESSED_DIR / "feature_columns.json"

    train_df.to_csv(train_out, index=False)
    active_states.to_csv(active_out, index=False)
    meta_out.write_text(json.dumps(FEATURE_COLUMNS, indent=2), encoding="utf-8")

    print(f"Eğitim veri seti hazır: {len(train_df):,} satır -> {train_out}")
    print(f"  - Gol/90 modeli için temiz satır sayısı (>=450 dk): {train_df['valid_for_g90_model'].sum():,}")
    print(f"Oyuncu başlangıç durumu tablosu: {len(active_states):,} oyuncu -> {active_out}")


if __name__ == "__main__":
    build_feature_datasets()
