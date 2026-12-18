"""
1. ADIM: Ham CSV Verilerini Temizleme ve Oyuncu-Sezon (Player-Season) Tablosu Üretme.

Bu script `archive/` klasöründeki maç bazlı Transfermarkt verilerini okur ve:
1. Her ligin/turnuvanın zorluk katsayısını (`league_strength`) veri odaklı hesaplar.
2. 1.89 milyon maç satırını `(player_id, season)` bazında kulüp sezon özetine dönüştürür.
3. `players.csv` ile birleştirerek yaş, mevki, boy, milli takım golleri ve kariyer
   başlangıç toplamlarını (`data/processed/player_seasons.csv` ve `players_catalog.csv`) üretir.
"""

from pathlib import Path
import numpy as np
import pandas as pd

from benchmarks import (
    MISSING_OFFICIAL_CLUB_GOALS_BY_PLAYER_ID,
    RONALDO_RECORD_GOALS,
    export_ronaldo_benchmark,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ARCHIVE_DIR = PROJECT_ROOT / "archive"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"


def compute_competition_strength(players_df: pd.DataFrame, competitions_df: pd.DataFrame) -> dict[str, float]:
    """
    Her turnuva/lig için 0.45 - 1.00 arasında bir zorluk katsayısı üretir.
    Mantık: Ligdeki oyuncuların ortalama piyasa değeri (log ölçekli) + elit kupa ağırlıkları.
    """
    valid_mv = players_df.dropna(subset=["current_club_domestic_competition_id", "market_value_in_eur"])
    valid_mv = valid_mv[valid_mv["market_value_in_eur"] > 0]

    league_mv = (
        valid_mv.groupby("current_club_domestic_competition_id")["market_value_in_eur"]
        .mean()
        .apply(np.log1p)
    )

    if len(league_mv) > 0:
        min_v, max_v = league_mv.min(), league_mv.max()
        norm_scores = 0.50 + 0.45 * ((league_mv - min_v) / max(max_v - min_v, 1e-6))
    else:
        norm_scores = pd.Series(dtype=float)

    strength_map: dict[str, float] = norm_scores.to_dict()

    # Bilinen üst düzey uluslararası kupalar ve büyük ligler için kalibrasyon
    fixed_overrides = {
        "CL": 1.00,    # UEFA Şampiyonlar Ligi
        "GB1": 0.96,   # Premier League
        "ES1": 0.93,   # LaLiga
        "IT1": 0.90,   # Serie A
        "L1": 0.89,    # Bundesliga
        "FR1": 0.86,   # Ligue 1
        "EL": 0.86,    # UEFA Avrupa Ligi
        "UCOL": 0.78,  # UEFA Konferans Ligi
        "PO1": 0.79,   # Liga Portugal
        "NL1": 0.78,   # Eredivisie
        "BRA1": 0.77,  # Brezilya Serie A
        "TR1": 0.74,   # Süper Lig
        "BE1": 0.74,   # Belçika Pro League
        "SA1": 0.72,   # Saudi Pro League
        "ARG1": 0.72,  # Arjantin Ligi
    }
    strength_map.update(fixed_overrides)

    # Kupa maçları için bağlı olduğu ülkenin lig gücünün %92'sini ata
    country_to_league_strength: dict[str, float] = {}
    for _, row in competitions_df.iterrows():
        cid = row["competition_id"]
        cname = row["country_name"]
        if row["type"] == "domestic_league" and pd.notna(cname) and cid in strength_map:
            country_to_league_strength[str(cname)] = strength_map[cid]

    for _, row in competitions_df.iterrows():
        cid = row["competition_id"]
        cname = str(row["country_name"]) if pd.notna(row["country_name"]) else ""
        if cid not in strength_map:
            if cname in country_to_league_strength:
                strength_map[cid] = round(country_to_league_strength[cname] * 0.92, 3)
            else:
                strength_map[cid] = 0.65

    return strength_map


def build_player_seasons() -> tuple[pd.DataFrame, pd.DataFrame]:
    print("[1/4] Ham CSV dosyaları okunuyor...")
    players = pd.read_csv(ARCHIVE_DIR / "players.csv")
    games = pd.read_csv(
        ARCHIVE_DIR / "games.csv",
        usecols=["game_id", "season", "competition_id", "competition_type"],
    )
    appearances = pd.read_csv(
        ARCHIVE_DIR / "appearances.csv",
        usecols=[
            "game_id",
            "player_id",
            "player_club_id",
            "date",
            "competition_id",
            "goals",
            "assists",
            "minutes_played",
            "yellow_cards",
            "red_cards",
        ],
    )
    competitions = pd.read_csv(ARCHIVE_DIR / "competitions.csv")

    print("[2/4] Lig zorluk katsayıları ve maç-sezon eşleşmeleri hesaplanıyor...")
    strength_map = compute_competition_strength(players, competitions)

    merged = appearances.merge(
        games[["game_id", "season", "competition_type"]],
        on="game_id",
        how="left",
    )

    # Milli takım turnuva maçlarını kulüp sezon tablosundan ayırıyoruz
    # (Çünkü milli takım golleri players.csv -> international_goals içinde eksiksiz tutuluyor;
    #  böylece hem çift sayımı önlüyoruz hem de sezonluk kulüp performansını homojen tutuyoruz.)
    club_apps = merged[merged["competition_type"] != "national_team_competition"].copy()

    club_apps["minutes_played"] = club_apps["minutes_played"].fillna(0).clip(lower=0, upper=130)
    club_apps["goals"] = club_apps["goals"].fillna(0).clip(lower=0)
    club_apps["assists"] = club_apps["assists"].fillna(0).clip(lower=0)
    club_apps["comp_strength"] = club_apps["competition_id"].map(strength_map).fillna(0.65)
    club_apps["weighted_strength"] = club_apps["comp_strength"] * club_apps["minutes_played"].clip(lower=1)
    club_apps["minutes_weight"] = club_apps["minutes_played"].clip(lower=1)
    club_apps["is_ucl"] = (club_apps["competition_id"] == "CL").astype(int)
    club_apps["ucl_minutes"] = club_apps["minutes_played"] * club_apps["is_ucl"]
    club_apps["ucl_goals"] = club_apps["goals"] * club_apps["is_ucl"]

    print("[3/4] (Oyuncu, Sezon) bazında istatistikler gruplanıyor...")
    season_df = (
        club_apps.groupby(["player_id", "season"], as_index=False)
        .agg(
            games_played=("game_id", "count"),
            minutes_played=("minutes_played", "sum"),
            goals=("goals", "sum"),
            assists=("assists", "sum"),
            yellow_cards=("yellow_cards", "sum"),
            red_cards=("red_cards", "sum"),
            ucl_minutes=("ucl_minutes", "sum"),
            ucl_goals=("ucl_goals", "sum"),
            weighted_strength_sum=("weighted_strength", "sum"),
            minutes_weight_sum=("minutes_weight", "sum"),
        )
    )

    season_df["league_strength"] = (
        season_df["weighted_strength_sum"] / season_df["minutes_weight_sum"]
    ).round(4)
    season_df.drop(columns=["weighted_strength_sum", "minutes_weight_sum"], inplace=True)

    # 90 dakika başına metrikler (çok az süre alanlarda aşırı uç değerleri önlemek için güvenli payda)
    nineties = season_df["minutes_played"] / 90.0
    season_df["goals_per_90"] = np.where(
        season_df["minutes_played"] >= 90,
        (season_df["goals"] / nineties).clip(upper=2.5),
        0.0,
    ).round(4)
    season_df["assists_per_90"] = np.where(
        season_df["minutes_played"] >= 90,
        (season_df["assists"] / nineties).clip(upper=2.5),
        0.0,
    ).round(4)
    season_df["ucl_share"] = np.where(
        season_df["minutes_played"] > 0,
        (season_df["ucl_minutes"] / season_df["minutes_played"]).clip(0, 1),
        0.0,
    ).round(4)

    # Oyuncu meta verilerini ekle
    player_cols = [
        "player_id",
        "name",
        "position",
        "sub_position",
        "date_of_birth",
        "height_in_cm",
        "foot",
        "country_of_citizenship",
        "current_club_name",
        "current_club_domestic_competition_id",
        "image_url",
        "last_season",
        "international_caps",
        "international_goals",
        "market_value_in_eur",
        "highest_market_value_in_eur",
    ]
    p_meta = players[player_cols].copy()
    p_meta["dob_dt"] = pd.to_datetime(p_meta["date_of_birth"], errors="coerce")
    p_meta["height_in_cm"] = pd.to_numeric(p_meta["height_in_cm"], errors="coerce")
    median_height = p_meta["height_in_cm"].median()
    p_meta["height_in_cm"] = p_meta["height_in_cm"].fillna(median_height)
    p_meta["international_goals"] = pd.to_numeric(p_meta["international_goals"], errors="coerce").fillna(0).astype(int)
    p_meta["international_caps"] = pd.to_numeric(p_meta["international_caps"], errors="coerce").fillna(0).astype(int)

    season_df = season_df.merge(
        p_meta[
            [
                "player_id",
                "name",
                "position",
                "sub_position",
                "dob_dt",
                "height_in_cm",
                "last_season",
                "international_goals",
                "international_caps",
            ]
        ],
        on="player_id",
        how="inner",
    )

    # Kalecileri gol rekoru modellemesinden çıkarıyoruz (modelin gol dağılımını bozmaması için)
    season_df = season_df[season_df["position"] != "Goalkeeper"].copy()
    season_df = season_df.dropna(subset=["dob_dt"]).copy()

    # Sezon ortası (1 Ocak {season+1}) itibarıyla oyuncunun tam yaşı
    season_midpoint = pd.to_datetime((season_df["season"] + 1).astype(str) + "-01-01")
    season_df["age"] = ((season_midpoint - season_df["dob_dt"]).dt.days / 365.25).round(2)
    season_df["age_int"] = np.floor(season_df["age"]).astype(int)
    season_df = season_df[(season_df["age"] >= 15.0) & (season_df["age"] <= 45.0)].copy()

    season_df.sort_values(["player_id", "season"], inplace=True)

    # Kümülatif kulüp istatistikleri
    season_df["cum_dataset_club_goals"] = season_df.groupby("player_id")["goals"].cumsum()
    season_df["cum_dataset_club_minutes"] = season_df.groupby("player_id")["minutes_played"].cumsum()

    print("[4/4] Oyuncu kataloğu ve kariyer toplam gol (baseline) tablosu oluşturuluyor...")
    club_totals = (
        season_df.groupby("player_id", as_index=False)
        .agg(
            dataset_club_goals=("goals", "sum"),
            dataset_club_assists=("assists", "sum"),
            dataset_club_minutes=("minutes_played", "sum"),
            dataset_club_games=("games_played", "sum"),
            first_dataset_season=("season", "min"),
            latest_dataset_season=("season", "max"),
            latest_age=("age", "last"),
            latest_league_strength=("league_strength", "last"),
        )
    )

    catalog = p_meta[p_meta["position"] != "Goalkeeper"].merge(club_totals, on="player_id", how="inner")
    catalog["missing_club_goals_adj"] = (
        catalog["player_id"].map(MISSING_OFFICIAL_CLUB_GOALS_BY_PLAYER_ID).fillna(0).astype(int)
    )
    catalog["total_career_goals"] = (
        catalog["dataset_club_goals"]
        + catalog["international_goals"]
        + catalog["missing_club_goals_adj"]
    )
    # Cristiano Ronaldo için kullanıcı kararına uygun kesin 991 gol sabitlemesi
    catalog.loc[catalog["player_id"] == 8198, "total_career_goals"] = RONALDO_RECORD_GOALS

    catalog["is_active"] = (catalog["last_season"] >= 2024).astype(int)
    catalog.drop(columns=["dob_dt"], inplace=True)
    season_df.drop(columns=["dob_dt"], inplace=True)

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    season_out = PROCESSED_DIR / "player_seasons.csv"
    catalog_out = PROCESSED_DIR / "players_catalog.csv"
    season_df.to_csv(season_out, index=False)
    catalog.to_csv(catalog_out, index=False)
    bench_out = export_ronaldo_benchmark(PROCESSED_DIR)

    print(f"Tamamlandı! Sezon tablosu: {len(season_df):,} satır -> {season_out}")
    print(f"Oyuncu kataloğu: {len(catalog):,} oyuncu -> {catalog_out}")
    print(f"Ronaldo benchmark (991 gol) -> {bench_out}")
    return season_df, catalog


if __name__ == "__main__":
    build_player_seasons()
