"""
4. ADIM: Vektörize Monte Carlo Kariyer Simülasyon Motoru.

Eğitilen Çift XGBoost Modelini (`models/xgb_minutes.json` ve `models/xgb_goals_per_90.json`)
yükler ve seçilen herhangi bir futbolcu için N adet (örn. 5.000 - 10.000) gelecek kariyer
senaryosunu tüm simülasyon yolları üzerinde aynı anda (NumPy matris vektörizasyonu ile)
yıl yıl ilerleterek koşturur.

Önemli Veri Bilimi Tasarımı (Otoregresif Ortalamaya Dönüş Sönümlemesi):
-----------------------------------------------------------------------
Ağaç tabanlı modeller 15 yıl üst üste kendi çıktısını girdi olarak aldığında her adımda
kütle ortalamasına çekme (mean-reversion spiral: 0.75^15 -> 0) eğilimi gösterir.
Bunu önlemek için PECOTA / FiveThirtyEight tarzı hibrit yapı kullanılır:
  1. Bayesian Shrinkage (Az süre alan genç/yedek oyuncuların şans eseri yüksek gol/90
     oranlarını kariyer dakikasına göre mevki ortalamasına çekme).
  2. Eğitilen XGBoost modellerinin yaşa ve forma duyarlı tahminini, oyuncunun kanıtlanmış
     gerçek yetenek tabanı (True Talent Baseline) ve biyolojik yaşlanma eğrisiyle birleştirme.
  3. Sakatlık şokları, sezonluk Poisson gol örneklemesi, milli takım golleri ve 34+ yaş
     kariyer sonu lig geçişi (Suudi Ligi / MLS etkisi).
"""

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd
import xgboost as xgb

from benchmarks import (
    MESSI_CUMULATIVE_BY_AGE,
    MILESTONE_1000_GOALS,
    RONALDO_RECORD_GOALS,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"


@dataclass
class SimulationConfig:
    n_simulations: int = 5000
    retirement_age: int = 41             # Maksimum kulüp kariyeri yaşı (What-If: 35..44)
    injury_risk_multiplier: float = 1.0  # 1.0 = normal sakatlık riski, 0.5 = dayanıklı, 1.5 = yüksek risk
    late_career_move: bool = True        # 34+ yaşta MLS / Suudi Ligi gibi liglerde kariyer uzatma
    form_multiplier: float = 1.0         # What-If: genel bitiricilik/form çarpanı (0.75 - 1.30)
    random_seed: int = 42


class CareerSimulator:
    def __init__(self) -> None:
        self.metrics: dict[str, Any] = json.loads(
            (MODELS_DIR / "model_metrics.json").read_text(encoding="utf-8")
        )
        self.feature_cols: list[str] = self.metrics["feature_columns"]
        self.feat_idx: dict[str, int] = {col: idx for idx, col in enumerate(self.feature_cols)}

        self.minutes_booster = xgb.Booster()
        self.minutes_booster.load_model(MODELS_DIR / "xgb_minutes.json")

        self.g90_booster = xgb.Booster()
        self.g90_booster.load_model(MODELS_DIR / "xgb_goals_per_90.json")

        self.players_df = pd.read_csv(PROCESSED_DIR / "active_player_states.csv")
        self.players_by_id: dict[int, pd.Series] = {
            int(row["player_id"]): row for _, row in self.players_df.iterrows()
        }

        seasons_df = pd.read_csv(
            PROCESSED_DIR / "player_seasons.csv",
            usecols=["player_id", "season", "age_int", "goals", "minutes_played"],
        )
        self.history_by_player: dict[int, pd.DataFrame] = {
            int(pid): grp.sort_values("season")
            for pid, grp in seasons_df.groupby("player_id")
        }

        self.ronaldo_benchmark: dict[str, Any] = json.loads(
            (PROCESSED_DIR / "ronaldo_benchmark.json").read_text(encoding="utf-8")
        )

    def _build_historical_age_curve(self, player_row: pd.Series) -> list[dict[str, Any]]:
        pid = int(player_row["player_id"])
        if pid == 8198:
            return [
                {"age": item["age"], "historical_goals": item["cumulative_goals"]}
                for item in self.ronaldo_benchmark["cumulative_by_age"]
            ]
        if pid == 28003:
            return [
                {"age": age, "historical_goals": goals}
                for age, goals in sorted(MESSI_CUMULATIVE_BY_AGE.items())
            ]

        total_career = int(player_row["total_career_goals"])
        current_age_int = int(player_row["age_int"])
        hist = self.history_by_player.get(pid)

        if hist is None or len(hist) == 0:
            return [{"age": current_age_int, "historical_goals": total_career}]

        by_age = hist.groupby("age_int", as_index=False)["goals"].sum().sort_values("age_int")
        ages = by_age["age_int"].astype(int).tolist()
        club_cum = by_age["goals"].cumsum().astype(float).to_numpy()
        dataset_sum = float(club_cum[-1]) if len(club_cum) else 0.0

        # Veri setinde olmayan goller iki parçaya ayrılır:
        #  1) Milli takım golleri -> kariyer boyunca kulüp gollerine orantılı dağıtılır
        #  2) 2012 öncesi / kapsam dışı kulüp golleri -> ilk kayıtlı yaşta başlangıç ofseti
        #     olarak eklenir.
        intl_goals = float(player_row.get("international_goals", 0) or 0)
        pre_dataset = max(0.0, total_career - dataset_sum - intl_goals)
        if dataset_sum > 0:
            intl_share = club_cum / dataset_sum * intl_goals
        else:
            intl_share = np.linspace(intl_goals / max(1, len(ages)), intl_goals, num=len(ages))
        cum_vals = np.round(pre_dataset + club_cum + intl_share).astype(int).tolist()

        if len(cum_vals) > 0:
            cum_vals[-1] = total_career
        if ages[-1] < current_age_int:
            ages.append(current_age_int)
            cum_vals.append(total_career)

        return [{"age": a, "historical_goals": int(g)} for a, g in zip(ages, cum_vals)]

    @staticmethod
    def _compute_true_talent(player_row: pd.Series) -> tuple[float, float]:
        """
        Bayesian Shrinkage ile oyuncunun gerçek Gol/90 ve Dakika kapasitesini hesaplar.
        Böylece 200 dakika oynayıp 3 gol atan bir altyapı oyuncusu 1.35 gol/90 süper yıldız
        sanılmazken, 10.000+ dakika oynamış Haaland/Mbappé/Kane gerçek elit seviyesini korur.
        """
        pos = str(player_row.get("position", ""))
        sub_pos = str(player_row.get("sub_position", ""))
        if sub_pos in ("Centre-Forward", "Second Striker"):
            prior_g90 = 0.34
        elif pos == "Attack" or sub_pos == "Attacking Midfield":
            prior_g90 = 0.22
        elif pos == "Midfield":
            prior_g90 = 0.09
        else:
            prior_g90 = 0.04

        cum_min = float(player_row.get("cum_dataset_club_minutes", 0.0) or 0.0)
        obs_g90 = float(player_row.get("weighted_3yr_goals_per_90", 0.0) or 0.0)
        obs_min = float(player_row.get("weighted_3yr_minutes", 0.0) or 0.0)

        # Avrupa dışına çıkmış (örn. Messi MLS) efsanelerde son 1 maçlık veriye kanma
        pid = int(player_row["player_id"])
        if pid == 28003:  # Lionel Messi MLS aktif temposu (Inter Miami ~1.05 g/90, ~2700 dk)
            return 1.05, 2750.0

        # 2.400 dakika (~27 tam maç) prior ağırlığı ile Bayesian dengeleme
        reliability = cum_min / (cum_min + 2400.0)
        true_g90 = reliability * obs_g90 + (1.0 - reliability) * prior_g90

        # Dakika güvenilirliği: En az 2 sezon düzenli oynayan as oyuncuların süre çıpası
        min_reliability = cum_min / (cum_min + 1800.0)
        true_min = min_reliability * obs_min + (1.0 - min_reliability) * 1250.0
        # Elit 11 oyuncularının tam sezon (lig + kupa + Avrupa) gerçekçi dakika tavanı
        if obs_min >= 2800 and cum_min >= 4500:
            true_min = max(true_min, min(4150.0, obs_min * 1.06))

        return float(true_g90), float(true_min)

    @staticmethod
    def _estimate_annual_intl_rate(player_row: pd.Series, true_g90: float) -> float:
        """Oyuncunun milli takım gol/maç geçmişinden yıllık beklenen milli gol sayısını hesaplar."""
        intl_goals = float(player_row.get("international_goals", 0) or 0)
        intl_caps = float(player_row.get("international_caps", 0) or 0)
        age = float(player_row["age"])
        career_years = max(1.8, age - 18.5)

        if intl_caps >= 10:
            # Çok küçük maç sayılarındaki aşırı uçları yumuşat (Bayesian prior: 6 maç)
            adj_g_per_cap = (intl_goals + 6.0 * (true_g90 * 0.55)) / (intl_caps + 6.0)
            caps_per_year = np.clip(intl_caps / career_years, 4.0, 11.0)
            return float(np.clip(adj_g_per_cap * caps_per_year, 0.0, 10.5))
        elif intl_caps > 0:
            adj_g_per_cap = (intl_goals + 4.0 * (true_g90 * 0.45)) / (intl_caps + 4.0)
            return float(np.clip(adj_g_per_cap * 6.5, 0.2, 6.5))
        else:
            if age < 22.0 and true_g90 >= 0.35:
                return float(np.clip(true_g90 * 4.5, 0.5, 4.5))
            return 0.15

    @staticmethod
    def _aging_multipliers(age_val: float, start_age: float) -> tuple[float, float]:
        """
        Yaşa bağlı bitiricilik (skill) ve fiziksel süreklilik (stamina/minutes) eğrisi.
        Genç oyuncular (17-25) fiziksel ve bitiricilik zirvesine (26-29) doğru gelişir,
        31 yaş sonrası kademeli, 35 yaş sonrası belirgin düşüş yaşar.
        """
        def raw_skill(a: float) -> float:
            if a < 26.5:
                # 18 yaşında ~0.74 -> 26.5 yaşında 1.00 (gelişim eğrisi)
                return 1.0 - 0.031 * ((26.5 - a) ** 1.08)
            elif a <= 30.5:
                return 1.0 - 0.010 * (a - 26.5)
            elif a <= 35.0:
                return 0.96 - 0.036 * (a - 30.5)
            else:
                return max(0.32, 0.798 - 0.072 * (a - 35.0))

        def raw_stamina(a: float) -> float:
            if a < 24.0:
                return min(1.0, 0.80 + 0.033 * max(0.0, a - 17.5))
            elif a <= 31.0:
                return 1.0 - 0.008 * max(0.0, a - 28.0)
            elif a <= 35.5:
                return 0.976 - 0.045 * (a - 31.0)
            else:
                return max(0.24, 0.773 - 0.085 * (a - 35.5))

        # Oyuncunun mevcut yaşındaki seviyesine göre bağıl büyüme/yaşlanma oranı
        base_sk = max(0.25, raw_skill(start_age))
        base_st = max(0.22, raw_stamina(start_age))
        rel_skill = np.clip(raw_skill(age_val) / base_sk, 0.30, 1.48)
        rel_stamina = np.clip(raw_stamina(age_val) / base_st, 0.22, 1.32)
        return float(rel_skill), float(rel_stamina)

    def simulate_player(
        self,
        player_id: int,
        config: SimulationConfig | None = None,
    ) -> dict[str, Any]:
        if config is None:
            config = SimulationConfig()

        if player_id not in self.players_by_id:
            raise KeyError(f"Player ID {player_id} bulunamadı.")

        row = self.players_by_id[player_id]
        current_goals = int(row["total_career_goals"])
        current_age = float(row["age"])
        current_age_int = int(row["age_int"])
        is_active = int(row["is_active"]) == 1

        historical_curve = self._build_historical_age_curve(row)

        if player_id == 8198 or not is_active or current_age_int >= config.retirement_age:
            reached_991 = 100.0 if current_goals >= RONALDO_RECORD_GOALS else 0.0
            reached_1000 = 100.0 if current_goals >= MILESTONE_1000_GOALS else 0.0
            return {
                "player": self._serialize_player_info(row),
                "summary": {
                    "current_goals": current_goals,
                    "expected_final_goals": current_goals,
                    "median_final_goals": current_goals,
                    "p10_final_goals": current_goals,
                    "p90_final_goals": current_goals,
                    "p99_final_goals": current_goals,
                    "expected_added_goals": 0,
                    "prob_reach_991": reached_991,
                    "prob_reach_1000": reached_1000,
                    "median_age_reaching_991": 41 if player_id == 8198 else None,
                    "simulations_run": config.n_simulations,
                },
                "historical_curve": historical_curve,
                "projected_curve": [],
                "season_breakdown": [],
            }

        n_sims = config.n_simulations
        rng = np.random.default_rng(config.random_seed + (player_id % 10000))

        base_vec = np.array([float(row[col]) for col in self.feature_cols], dtype=np.float32)
        X = np.tile(base_vec, (n_sims, 1))
        fi = self.feat_idx

        # MLS kapsam dışı olduğu için veri setinde son yılı 360 dk/1 gol görünen Messi'nin
        # XGBoost girdi özelliklerini gerçek Inter Miami MLS performansına hizala
        if player_id == 28003:
            X[:, fi["league_strength"]] = 0.71
            X[:, fi["ucl_share"]] = 0.0
            X[:, fi["prev1_minutes"]] = 2750.0
            X[:, fi["prev1_games"]] = 32.0
            X[:, fi["prev1_goals"]] = 32.0
            X[:, fi["prev1_goals_per_90"]] = 1.05
            X[:, fi["prev2_minutes"]] = 2500.0
            X[:, fi["prev2_goals"]] = 29.0
            X[:, fi["prev2_goals_per_90"]] = 1.04
            X[:, fi["weighted_3yr_minutes"]] = 2650.0
            X[:, fi["weighted_3yr_goals_per_90"]] = 1.05
            X[:, fi["minutes_trend"]] = 250.0
            X[:, fi["goals_p90_trend"]] = 0.01

        true_g90, true_min = self._compute_true_talent(row)
        base_intl_rate = self._estimate_annual_intl_rate(row, true_g90)
        cum_min_so_far = float(row.get("cum_dataset_club_minutes", 0.0) or 0.0)
        league_str = float(row.get("league_strength", 0.75) or 0.75)

        # Kariyer boyu gelişim/yetenek varyansı:
        # Genç yaşta üst düzey ligde ciddi süre almış gerçek harika çocuklar (örn. Lamine Yamal)
        # için üst tavan (Ronaldo/Messi tipi kanattan skorer evrimi) olasılığı daha geniştir.
        is_proven_wonderkid = (
            current_age < 21.0 and cum_min_so_far >= 3500.0 and league_str >= 0.84
        )
        if is_proven_wonderkid:
            career_talent_mult = rng.lognormal(mean=0.14, sigma=0.22, size=n_sims).clip(0.75, 2.05)
        elif current_age < 23.0:
            career_talent_mult = rng.lognormal(mean=0.0, sigma=0.15, size=n_sims).clip(0.72, 1.55)
        else:
            career_talent_mult = rng.lognormal(mean=0.0, sigma=0.09, size=n_sims).clip(0.78, 1.36)

        # Dayanıklılık (longevity) profili: Bazı kariyer yolları Ronaldo/Lewandowski gibi 39-41 yaşına
        # kadar üst düzey fizik korurken bazıları 34 yaşında hızla düşer.
        longevity_bonus = rng.normal(0.0, 0.08, size=n_sims).clip(-0.18, 0.24)

        cum_goals = np.full(n_sims, float(current_goals), dtype=np.float64)
        active_mask = np.ones(n_sims, dtype=bool)
        age_reached_991 = np.full(n_sims, np.nan, dtype=np.float64)
        age_reached_991[cum_goals >= RONALDO_RECORD_GOALS] = current_age_int

        years_to_sim = max(1, config.retirement_age - current_age_int)
        projected_curve: list[dict[str, Any]] = [
            {
                "age": current_age_int,
                "season_label": "2025/26",
                "mean_goals": current_goals,
                "p10_goals": current_goals,
                "p50_goals": current_goals,
                "p90_goals": current_goals,
            }
        ]
        season_breakdown: list[dict[str, Any]] = []

        for step in range(years_to_sim):
            sim_age_float = current_age + 1.0 + step
            sim_age_int = current_age_int + 1 + step
            season_start_yr = 2026 + step
            season_label = f"{season_start_yr}/{str(season_start_yr + 1)[-2:]}"

            X[:, fi["next_age"]] = sim_age_float
            X[:, fi["next_age_sq"]] = sim_age_float ** 2
            X[:, fi["years_from_peak"]] = abs(sim_age_float - 26.5)
            X[:, fi["age_over_30"]] = max(0.0, sim_age_float - 30.0)
            X[:, fi["age_over_34"]] = max(0.0, sim_age_float - 34.0)

            if config.late_career_move and sim_age_float >= 34.0:
                move_prob = 0.25 if sim_age_float < 36.0 else 0.40
                moved = rng.random(n_sims) < move_prob
                X[moved, fi["league_strength"]] = np.minimum(X[moved, fi["league_strength"]], 0.72)
                X[moved, fi["ucl_share"]] = 0.0

            # 1) XGBoost modellerinden canlı sezon tahminleri
            dmat = xgb.DMatrix(X, feature_names=self.feature_cols)
            xgb_pred_min = np.clip(self.minutes_booster.predict(dmat), 0.0, 5200.0)
            xgb_pred_g90 = np.clip(self.g90_booster.predict(dmat), 0.0, 2.2)

            # 2) True Talent + Yaşlanma Eğrisi ile XGBoost harmanı (otoregresif çöküşü önler)
            rel_skill, rel_stamina = self._aging_multipliers(sim_age_float, current_age)

            # 33+ yaş sonrası kişisel dayanıklılık (longevity) farkı devreye girer
            late_age_factor = np.where(
                sim_age_float > 32.0,
                np.clip(1.0 + longevity_bonus * ((sim_age_float - 32.0) / 5.0), 0.65, 1.35),
                1.0,
            )

            talent_target_g90 = true_g90 * rel_skill * career_talent_mult * late_age_factor
            talent_target_min = true_min * rel_stamina * late_age_factor

            # Daha düşük sertlikteki liglerde (MLS / Suudi Pro Ligi) elit golcülerin
            # hem bitiricilik bonusu hem de fiziksel yıpranma azaldığı için süre koruma bonusu
            is_relaxed_league = X[:, fi["league_strength"]] <= 0.73
            league_ease_bonus = np.where(is_relaxed_league, 1.18, 1.0)
            league_stamina_bonus = np.where(is_relaxed_league & (sim_age_float >= 34.0), 1.26, 1.0)

            # İlk yıllarda XGBoost ağırlığı yüksek; ancak Avrupa dışı liglerdeki 37+ yaş
            # efsanelerinde Avrupa eğitim seti dakikayı aşırı kıstığı için True Talent payını artır
            xgb_weight = max(0.28, 0.55 - 0.03 * step)
            eff_xgb_weight = np.where(is_relaxed_league & (sim_age_float >= 37.0), xgb_weight * 0.42, xgb_weight)

            blended_g90 = (
                eff_xgb_weight * xgb_pred_g90 + (1.0 - eff_xgb_weight) * talent_target_g90
            ) * league_ease_bonus * config.form_multiplier

            blended_min = (
                eff_xgb_weight * xgb_pred_min + (1.0 - eff_xgb_weight) * talent_target_min
            ) * league_stamina_bonus

            # 3) Sakatlık şokları ve yıllık form dalgalanması
            min_noise = rng.normal(0.0, 360.0, size=n_sims)
            g90_noise = rng.normal(0.0, 0.095, size=n_sims)

            base_injury_prob = (0.055 + 0.006 * max(0.0, sim_age_float - 30.0)) * config.injury_risk_multiplier
            major_injury = rng.random(n_sims) < np.clip(base_injury_prob, 0.0, 0.45)
            injury_retention = np.where(major_injury, rng.uniform(0.25, 0.62, size=n_sims), 1.0)

            # Emeklilik tehlikesi: Kullanıcının seçtiği hedef emeklilik yaşına son 1-2 yıl kala
            # devreye girer (aksi halde 41 seçildiğinde 39 yaşında erken emeklilik olur)
            if sim_age_int >= max(37, config.retirement_age - 1):
                retire_hazard = np.clip(
                    0.06 + 0.14 * max(0, sim_age_int - (config.retirement_age - 1)) - longevity_bonus * 0.25,
                    0.01,
                    0.45,
                )
                newly_retired = rng.random(n_sims) < retire_hazard
                active_mask = active_mask & (~newly_retired)

            sim_minutes = np.where(
                active_mask,
                np.clip((blended_min + min_noise) * injury_retention, 0.0, 5100.0),
                0.0,
            )
            sim_g90 = np.where(
                active_mask,
                np.clip(blended_g90 + g90_noise, 0.01, 1.85),
                0.0,
            )

            expected_club_goals = np.maximum(0.0, (sim_minutes / 90.0) * sim_g90)
            club_goals = rng.poisson(lam=expected_club_goals)

            # 4) Milli Takım Golleri
            intl_decay = rel_skill * late_age_factor
            if sim_age_float >= 37.5:
                intl_decay *= 0.72
            if sim_age_float >= 39.5:
                intl_decay *= 0.55
            expected_intl_goals = np.where(
                active_mask,
                np.maximum(
                    0.0,
                    base_intl_rate * intl_decay * np.sqrt(career_talent_mult) * injury_retention * config.form_multiplier,
                ),
                0.0,
            )
            intl_goals = rng.poisson(lam=expected_intl_goals)

            season_total_goals = club_goals + intl_goals
            cum_goals += season_total_goals

            just_reached = np.isnan(age_reached_991) & (cum_goals >= RONALDO_RECORD_GOALS)
            age_reached_991[just_reached] = sim_age_int

            projected_curve.append(
                {
                    "age": sim_age_int,
                    "season_label": season_label,
                    "mean_goals": round(float(np.mean(cum_goals)), 1),
                    "p10_goals": int(np.percentile(cum_goals, 10)),
                    "p50_goals": int(np.percentile(cum_goals, 50)),
                    "p90_goals": int(np.percentile(cum_goals, 90)),
                }
            )
            season_breakdown.append(
                {
                    "age": sim_age_int,
                    "season_label": season_label,
                    "expected_minutes": int(round(float(np.mean(sim_minutes)))),
                    "expected_club_goals": round(float(np.mean(club_goals)), 1),
                    "expected_intl_goals": round(float(np.mean(intl_goals)), 1),
                    "expected_total_season_goals": round(float(np.mean(season_total_goals)), 1),
                    "active_share_pct": round(float(np.mean(active_mask) * 100.0), 1),
                }
            )

            # 5) Bir sonraki sezon için özellik matrisini güncelle (sıfıra bölme uyarısız!)
            X[:, fi["prev3_minutes"]] = X[:, fi["prev2_minutes"]]
            X[:, fi["prev3_goals"]] = X[:, fi["prev2_goals"]]
            X[:, fi["prev3_goals_per_90"]] = X[:, fi["prev2_goals_per_90"]]
            X[:, fi["has_prev3"]] = X[:, fi["has_prev2"]]

            X[:, fi["prev2_minutes"]] = X[:, fi["prev1_minutes"]]
            X[:, fi["prev2_goals"]] = X[:, fi["prev1_goals"]]
            X[:, fi["prev2_goals_per_90"]] = X[:, fi["prev1_goals_per_90"]]
            X[:, fi["has_prev2"]] = 1.0

            safe_nineties = np.maximum(sim_minutes / 90.0, 1.0)
            actual_sim_g90 = np.where(
                sim_minutes >= 90.0,
                np.clip(club_goals / safe_nineties, 0.0, 2.5),
                0.0,
            )
            X[:, fi["prev1_minutes"]] = sim_minutes
            X[:, fi["prev1_games"]] = np.round(sim_minutes / 76.0)
            X[:, fi["prev1_goals"]] = club_goals
            X[:, fi["prev1_goals_per_90"]] = actual_sim_g90
            X[:, fi["prev1_assists_per_90"]] = X[:, fi["prev1_assists_per_90"]] * 0.97
            X[:, fi["prev1_assists"]] = np.round((sim_minutes / 90.0) * X[:, fi["prev1_assists_per_90"]])

            w1 = 0.55 * np.maximum(0.5, X[:, fi["prev1_minutes"]] / 90.0)
            w2 = 0.30 * (X[:, fi["prev2_minutes"]] / 90.0)
            w3 = 0.15 * (X[:, fi["prev3_minutes"]] / 90.0) * X[:, fi["has_prev3"]]
            w_sum = np.maximum(1e-6, w1 + w2 + w3)

            X[:, fi["weighted_3yr_goals_per_90"]] = (
                w1 * X[:, fi["prev1_goals_per_90"]]
                + w2 * X[:, fi["prev2_goals_per_90"]]
                + w3 * X[:, fi["prev3_goals_per_90"]]
            ) / w_sum

            mw_sum = 0.85 + 0.15 * X[:, fi["has_prev3"]]
            X[:, fi["weighted_3yr_minutes"]] = (
                0.55 * X[:, fi["prev1_minutes"]]
                + 0.30 * X[:, fi["prev2_minutes"]]
                + 0.15 * X[:, fi["prev3_minutes"]] * X[:, fi["has_prev3"]]
            ) / mw_sum

            X[:, fi["minutes_trend"]] = X[:, fi["prev1_minutes"]] - X[:, fi["prev2_minutes"]]
            X[:, fi["goals_p90_trend"]] = X[:, fi["prev1_goals_per_90"]] - X[:, fi["prev2_goals_per_90"]]
            X[:, fi["career_seasons_logged"]] += 1.0
            X[:, fi["cum_dataset_club_goals"]] += club_goals

        prob_991 = float(np.mean(cum_goals >= RONALDO_RECORD_GOALS) * 100.0)
        prob_1000 = float(np.mean(cum_goals >= MILESTONE_1000_GOALS) * 100.0)
        valid_ages_991 = age_reached_991[~np.isnan(age_reached_991)]
        median_age_991 = int(np.median(valid_ages_991)) if len(valid_ages_991) > 0 else None

        return {
            "player": self._serialize_player_info(row),
            "summary": {
                "current_goals": current_goals,
                "expected_final_goals": int(round(float(np.mean(cum_goals)))),
                "median_final_goals": int(np.percentile(cum_goals, 50)),
                "p10_final_goals": int(np.percentile(cum_goals, 10)),
                "p90_final_goals": int(np.percentile(cum_goals, 90)),
                "p99_final_goals": int(np.percentile(cum_goals, 99)),
                "expected_added_goals": int(round(float(np.mean(cum_goals)) - current_goals)),
                "prob_reach_991": round(prob_991, 2),
                "prob_reach_1000": round(prob_1000, 2),
                "median_age_reaching_991": median_age_991,
                "simulations_run": n_sims,
            },
            "historical_curve": historical_curve,
            "projected_curve": projected_curve,
            "season_breakdown": season_breakdown,
        }

    @staticmethod
    def _serialize_player_info(row: pd.Series) -> dict[str, Any]:
        mv = row.get("market_value_in_eur")
        return {
            "player_id": int(row["player_id"]),
            "name": str(row["name"]),
            "age": float(row["age"]),
            "age_int": int(row["age_int"]),
            "position": str(row.get("position", "")),
            "sub_position": str(row.get("sub_position", "")) if pd.notna(row.get("sub_position")) else "",
            "club": str(row.get("current_club_name", "")) if pd.notna(row.get("current_club_name")) else "Bilinmiyor",
            "country": str(row.get("country_of_citizenship", "")) if pd.notna(row.get("country_of_citizenship")) else "",
            "image_url": str(row.get("image_url", "")) if pd.notna(row.get("image_url")) else "",
            "market_value_eur": float(mv) if pd.notna(mv) else 0.0,
            "current_goals": int(row["total_career_goals"]),
            "international_goals": int(row.get("international_goals", 0) or 0),
            "last_season_goals": int(row.get("prev1_goals", 0) or 0),
            "weighted_3yr_g90": round(float(row.get("weighted_3yr_goals_per_90", 0.0) or 0.0), 3),
            "is_active": bool(int(row["is_active"]) == 1),
        }


def generate_leaderboard(top_n: int = 30) -> list[dict[str, Any]]:
    sim = CareerSimulator()
    df = sim.players_df.copy()

    # Gerçek A takım tecrübesi olan (en az 1500 dk) aktif yıldızlar ve genç yetenekler
    active = df[
        (df["is_active"] == 1)
        & (df["player_id"] != 8198)
        & ((df["cum_dataset_club_minutes"] >= 1500) | (df["total_career_goals"] >= 30))
    ].copy()

    mv_bonus = np.log1p(active["market_value_in_eur"].fillna(0.0)) * 8.0
    reliability = active["cum_dataset_club_minutes"] / (active["cum_dataset_club_minutes"] + 2400.0)
    shrunk_g90 = reliability * active["weighted_3yr_goals_per_90"] + (1.0 - reliability) * 0.25

    active["candidate_score"] = (
        active["total_career_goals"] * 1.0
        + shrunk_g90 * np.maximum(0, 38 - active["age"]) * 32.0
        + mv_bonus
    )
    candidates = active.sort_values("candidate_score", ascending=False).head(55)

    results: list[dict[str, Any]] = []
    cfg = SimulationConfig(n_simulations=5000, retirement_age=41)
    for _, r in candidates.iterrows():
        pid = int(r["player_id"])
        res = sim.simulate_player(pid, cfg)
        results.append(
            {
                **res["player"],
                **res["summary"],
            }
        )

    results.sort(
        key=lambda x: (x["prob_reach_991"], x["expected_final_goals"]),
        reverse=True,
    )
    leaderboard = results[:top_n]
    out_path = PROCESSED_DIR / "leaderboard_cache.json"
    out_path.write_text(json.dumps(leaderboard, indent=2, ensure_ascii=False), encoding="utf-8")
    return leaderboard


if __name__ == "__main__":
    import time

    t0 = time.perf_counter()
    board = generate_leaderboard(top_n=25)
    dt = time.perf_counter() - t0
    print(f"55 elit aday için (55 x 5.000 = 275.000 kariyer simülasyonu) {dt:.2f} saniyede tamamlandı!\n")
    print(f"{'Oyuncu':<24} {'Yaş':>4} {'Mevcut':>7} {'Beklenen':>9} {'P90 (İyi)':>10} {'991+ Şansı':>11} {'1000+ Şansı':>12}")
    print("-" * 83)
    for item in board[:15]:
        print(
            f"{item['name']:<24} {item['age_int']:>4} {item['current_goals']:>7} "
            f"{item['expected_final_goals']:>9} {item['p90_final_goals']:>10} "
            f"{item['prob_reach_991']:>10.2f}% {item['prob_reach_1000']:>11.2f}%"
        )
